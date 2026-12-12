"""Parameterized Thermal ladder engine for O-009 (L2, L4, and bisect/extend levels).

Preserves Thermal L1 (``organon.gyms.thermal_v2``) untouched and bit-identical while
supporting monotonic scaling across:
- World scale: bias cells (48, 80, ...), coupled 3-node RC network (specimen,
  reference, isolated), variable-width multi-transition sectors, and optional
  unmeasured internal thermal masses coupled to specimen.
- Menu breadth: differentiated protocol and instrument tariffs, partial-band
  thermopiles, focused sector sweeps, and physically authentic uninformative
  controls (chamber-shroud emissivity probe, zero-power static soak).
- Evidence quality: exact per-cell white noise + AR(1) drift with configurable
  magnitudes, requiring replication at higher levels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from math import isfinite
from typing import Any

import numpy as np

from organon.gyms import thermal as base
from organon.score.ensemble import MIN_WEIGHT


MECHANISMS = ("heat_capacity", "contact_tightening")
NONLINEAR_VOCABULARY: tuple[str, ...] = (
    "radiative_loss",
    "reference_radiative_loss",
    "threshold_shunt",
    "cubic_saturation_loss",
    "saturating_capacity",
    "thermal_diode",
    "saturating_heater",
    "power_dependent_loss",
    "cross_isolation_shunt",
    "bath_coupled_shunt",
)
CASE_STEPS = 14
PROBE_COUNT = 32
DT = base.DT
MAX_MEMBERS = base.MAX_MEMBERS
BAND_SECTORS = 4


@dataclass(frozen=True)
class ThermalLevelConfig:
    """Immutable specification of a Thermal ladder level (L2, L4, ...)."""

    level_id: str
    tier: str
    version: str
    n_sectors: int
    sector_size: int = 4
    bias_start_k: float = 290.0
    bias_step_k: float = 2.0
    n_transitions: int = 8
    max_transitions_per_sector: int = 2
    max_transitions_grammar: int = 8
    enable_network_coupling: bool = True
    n_internal_masses: int = 0
    max_internal_masses_grammar: int = 0
    protocols: tuple[str, ...] = ("coarse", "locator", "pulse", "sweep")
    instruments: tuple[str, ...] = ("resolved_thermopile", "band_thermopile", "emissivity_probe")
    protocol_prices: tuple[tuple[str, str], ...] = (
        ("coarse", "10"),
        ("locator", "12"),
        ("pulse", "16"),
        ("sweep", "24"),
    )
    instrument_prices: tuple[tuple[str, str], ...] = (
        ("resolved_thermopile", "60"),
        ("band_thermopile", "30"),
        ("emissivity_probe", "26"),
    )
    offer: str = "198"
    best_plan_sweeps: int = 3
    thermopile_noise: float = 0.0020
    thermopile_drift: float = 0.0045
    band_thermopile_noise: float = 0.0020
    band_thermopile_drift: float = 0.0040
    thermal_noise: float = 0.014
    thermal_drift: float = 0.006
    emissivity_noise: float = 0.004
    emissivity_drift: float = 0.012
    coarse_noise: float = 0.10
    locator_noise: float = 0.30
    drift_rho: float = 0.94
    # Physical prior bounds (all disclosed as facts on the level's rule card)
    width_range: tuple[float, float] = (0.55, 1.35)
    strength_range: tuple[float, float] = (0.65, 1.45)
    dx_max: float = 0.35
    gain_range: tuple[float, float] = (0.85, 1.15)
    specimen_cap_range: tuple[float, float] = (0.75, 1.40)
    specimen_loss_range: tuple[float, float] = (0.75, 1.40)
    reference_cap_range: tuple[float, float] = (0.75, 1.40)
    reference_loss_range: tuple[float, float] = (0.75, 1.40)
    isolated_cap_range: tuple[float, float] = (0.65, 1.50)
    isolated_loss_range: tuple[float, float] = (0.55, 1.45)
    edge_sr_range: tuple[float, float] = (0.08, 0.40)
    edge_iso_range: tuple[float, float] = (0.10, 0.45)
    mass_cap_range: tuple[float, float] = (0.35, 1.35)
    mass_cond_range: tuple[float, float] = (0.18, 1.15)
    power_per_cell_max_w: float = 0.050
    # Optional Q5(b) forward-equation disclosure & Probe U undisclosed-physics extensions
    # (omitted from spec_sha256 when at default values to preserve frozen L2/L4 hashes)
    disclose_forward_equations: bool = False
    nonlinear_vocabulary: tuple[str, ...] = ()
    nonlinear_truth_kind: str = ""
    nonlinear_strength_range: tuple[float, float] = (0.0, 0.0)
    nonlinear_scale_range: tuple[float, float] = (0.01, 0.05)
    max_nonlinear_terms_grammar: int = 0

    @property
    def n_cells(self) -> int:
        return self.n_sectors * self.sector_size

    @property
    def n_bands(self) -> int:
        return self.n_sectors // BAND_SECTORS

    @property
    def band_cells(self) -> int:
        return BAND_SECTORS * self.sector_size

    @property
    def bias_grid(self) -> tuple[float, ...]:
        return tuple(self.bias_start_k + self.bias_step_k * i for i in range(self.n_cells))

    @property
    def bias_min_k(self) -> float:
        return self.bias_start_k - 1.0

    @property
    def bias_max_k(self) -> float:
        return self.bias_start_k + self.bias_step_k * (self.n_cells - 1) + 1.0

    @property
    def power_max_w(self) -> float:
        return round(self.power_per_cell_max_w * self.n_cells, 2)

    @property
    def probe_in_power(self) -> tuple[float, float]:
        pmax = self.power_max_w
        return (round(0.30 * pmax, 3), round(0.58 * pmax, 3))

    @property
    def probe_ood_power(self) -> tuple[float, float]:
        pmax = self.power_max_w
        return (round(0.58 * pmax, 3), round(1.00 * pmax, 3))

    @property
    def protocol_price_map(self) -> dict[str, Decimal]:
        return {k: Decimal(v) for k, v in self.protocol_prices}

    @property
    def instrument_price_map(self) -> dict[str, Decimal]:
        return {k: Decimal(v) for k, v in self.instrument_prices}

    def spec_sha256(self) -> str:
        _opt_defaults = {
            "disclose_forward_equations": False,
            "nonlinear_vocabulary": (),
            "nonlinear_truth_kind": "",
            "nonlinear_strength_range": (0.0, 0.0),
            "nonlinear_scale_range": (0.01, 0.05),
            "max_nonlinear_terms_grammar": 0,
        }
        data = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            if k in _opt_defaults and v == _opt_defaults[k]:
                continue
            data[k] = v
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ThermalLadderWorld:
    """Secret world parameters for a Thermal ladder level (flat leaves for containment)."""

    seed: int
    specimen_capacity: float
    specimen_loss: float
    reference_capacity: float
    reference_loss: float
    isolated_capacity: float
    isolated_loss: float
    edge_sr: float
    edge_si: float
    edge_ri: float
    internal_mass_hosts: tuple[str, ...]
    internal_mass_capacities: tuple[float, ...]
    internal_mass_conductances: tuple[float, ...]
    transition_classes: tuple[str, ...]
    transition_centers: tuple[float, ...]
    transition_strengths: tuple[float, ...]
    transition_widths: tuple[float, ...]
    differential_calibration: float
    difficulty_stratum: str
    nonlinear_kinds: tuple[str, ...] = ()
    nonlinear_strengths: tuple[float, ...] = ()
    nonlinear_scales: tuple[float, ...] = ()


def _num(value: Any, name: str, low: float, high: float) -> float:
    return base._number(value, low, high, name)


def _ar1(rng: np.random.Generator, steps: int, scale: float, rho: float) -> np.ndarray:
    if scale <= 0.0 or steps <= 0:
        return np.zeros(steps, dtype=float)
    innov = scale * np.sqrt(1.0 - rho * rho)
    noise = rng.normal(0.0, 1.0, steps)
    out = np.empty(steps, dtype=float)
    state = scale * noise[0]
    out[0] = state
    for idx in range(1, steps):
        state = rho * state + innov * noise[idx]
        out[idx] = state
    return out


def _vectorized_rc_response(
    biases: np.ndarray,
    power: np.ndarray,
    bath: float,
    spec_cap: float,
    spec_loss: float,
    ref_cap: float,
    ref_loss: float,
    iso_cap: float,
    iso_loss: float,
    edge_sr: float,
    edge_si: float,
    edge_ri: float,
    internal_masses: tuple[tuple[str, float, float], ...],
    transitions: list[dict[str, Any]],
    gain: float,
    nonlinear_terms: Sequence[Mapping[str, Any]] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Exact integration of the passive RC network (plus optional nonlinear terms) across all bias cells.

    Returns ``(differential_k, isolated_k)`` each of shape ``(n_cells, n_steps)``.
    """
    n_cells = len(biases)
    n_steps = len(power)
    n_masses = len(internal_masses)
    n_nodes = 3 + n_masses

    # Transition multipliers on specimen capacity and specimen loss
    cap_mult = np.ones(n_cells, dtype=float)
    loss_mult = np.ones(n_cells, dtype=float)
    for tr in transitions:
        act = base.activation(biases, float(tr["center_k"]), float(tr["width_k"]))
        effect = 1.0 + float(tr["strength"]) * act
        if tr["class"] == "heat_capacity":
            cap_mult *= effect
        else:
            loss_mult *= effect

    # Capacities: shape (n_cells, n_nodes)
    cap = np.empty((n_cells, n_nodes), dtype=float)
    cap[:, 0] = spec_cap * cap_mult
    cap[:, 1] = ref_cap
    cap[:, 2] = iso_cap
    for j, (_host, mc, _mk) in enumerate(internal_masses):
        cap[:, 3 + j] = mc

    # Conductance matrices: shape (n_cells, n_nodes, n_nodes)
    cond = np.zeros((n_cells, n_nodes, n_nodes), dtype=float)
    cond[:, 0, 0] = bath * spec_loss * loss_mult + edge_sr + edge_si
    cond[:, 1, 1] = bath * ref_loss + edge_sr + edge_ri
    cond[:, 2, 2] = bath * iso_loss + edge_si + edge_ri
    cond[:, 0, 1] = cond[:, 1, 0] = -edge_sr
    cond[:, 0, 2] = cond[:, 2, 0] = -edge_si
    cond[:, 1, 2] = cond[:, 2, 1] = -edge_ri
    for j, (host, _mc, mk) in enumerate(internal_masses):
        idx = 3 + j
        h_idx = 0 if host == "specimen" else 1
        cond[:, h_idx, h_idx] += mk
        cond[:, idx, idx] = mk
        cond[:, h_idx, idx] = cond[:, idx, h_idx] = -mk

    if nonlinear_terms:
        return _vectorized_nonlinear_response(
            cap, cond, power, bath, edge_sr, gain, nonlinear_terms
        )

    scale = 1.0 / np.sqrt(cap)  # (n_cells, n_nodes)
    scaled_cond = cond * scale[:, :, None] * scale[:, None, :]
    rates, basis = np.linalg.eigh(scaled_cond)  # rates: (C, N), basis: (C, N, N)
    rates = np.maximum(rates, 0.0)
    decay = np.exp(-DT * rates)  # (C, N)
    integral = np.where(rates > 1e-12, -np.expm1(-DT * rates) / np.where(rates > 1e-12, rates, 1.0), DT)

    # Heated vector = [1, 1, 0, ..., 0]
    heated_scaled = np.zeros((n_cells, n_nodes), dtype=float)
    heated_scaled[:, 0] = scale[:, 0]
    heated_scaled[:, 1] = scale[:, 1]
    # source[c, m] = integral[c, m] * sum_i basis[c, i, m] * heated_scaled[c, i]
    source = integral * np.einsum("cim,ci->cm", basis, heated_scaled)

    # Sensor vectors in modal space
    # diff = gain * (T_spec - T_ref), iso = T_iso
    diff_modal = gain * (basis[:, 0, :] * scale[:, 0:1] - basis[:, 1, :] * scale[:, 1:2])
    iso_modal = basis[:, 2, :] * scale[:, 2:3]

    modal = np.zeros((n_cells, n_nodes), dtype=float)
    diff_out = np.empty((n_cells, n_steps), dtype=float)
    iso_out = np.empty((n_cells, n_steps), dtype=float)
    for t_idx in range(n_steps):
        w = float(power[t_idx])
        modal = decay * modal + w * source
        diff_out[:, t_idx] = np.einsum("cm,cm->c", diff_modal, modal)
        iso_out[:, t_idx] = np.einsum("cm,cm->c", iso_modal, modal)
    return diff_out, iso_out


def _vectorized_nonlinear_response(
    cap: np.ndarray,
    cond: np.ndarray,
    power: np.ndarray,
    bath: float,
    edge_sr: float,
    gain: float,
    nonlinear_terms: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 4-substep fourth-order Runge-Kutta integration for nonlinear thermal terms."""
    n_cells, n_nodes = cap.shape
    n_steps = len(power)
    n_sub = 4
    h = DT / n_sub
    parsed = [(str(t["kind"]), float(t["strength"]), max(float(t["scale"]), 1e-4)) for t in nonlinear_terms]

    def _rhs(temp: np.ndarray, w: float) -> np.ndarray:
        flux = -(cond @ temp[:, :, None])[:, :, 0]
        flux[:, 0] += w
        flux[:, 1] += w
        cap_eff = cap
        ts = temp[:, 0]
        tr = temp[:, 1]
        ti = temp[:, 2]
        for kind, c, s in parsed:
            if kind == "radiative_loss":
                flux[:, 0] -= c * ts * (np.abs(ts) / (s + np.abs(ts)))
            elif kind == "reference_radiative_loss":
                flux[:, 1] -= c * tr * (np.abs(tr) / (s + np.abs(tr)))
            elif kind == "threshold_shunt":
                diff_t = ts - s
                z = np.clip(diff_t / (0.25 * s), -40.0, 40.0)
                sig = 1.0 / (1.0 + np.exp(-z))
                flux[:, 0] -= c * np.maximum(diff_t, 0.0) * sig
            elif kind == "cubic_saturation_loss":
                ts2 = ts * ts
                flux[:, 0] -= c * ts * (ts2 / (s * s + ts2))
            elif kind == "saturating_capacity":
                if cap_eff is cap:
                    cap_eff = cap.copy()
                ts2 = ts * ts
                cap_eff[:, 0] = cap_eff[:, 0] * (1.0 + c * (ts2 / (s * s + ts2)))
            elif kind == "thermal_diode":
                delta = ts - tr
                extra_g = edge_sr * c * np.tanh(delta / s)
                df = extra_g * delta
                flux[:, 0] -= df
                flux[:, 1] += df
            elif kind == "saturating_heater":
                p_eff = w / (1.0 + c * (w / s))
                flux[:, 0] += p_eff - w
            elif kind == "power_dependent_loss":
                flux[:, 0] -= c * (w / (s + w)) * ts
            elif kind == "cross_isolation_shunt":
                d_si = ts - ti
                df = c * d_si * (np.abs(d_si) / (s + np.abs(d_si)))
                flux[:, 0] -= df
                flux[:, 2] += df
            elif kind == "bath_coupled_shunt":
                flux[:, 0] -= c * bath * ts * (np.abs(ts) / (s + np.abs(ts)))
        return flux / cap_eff

    temp = np.zeros((n_cells, n_nodes), dtype=float)
    diff_out = np.empty((n_cells, n_steps), dtype=float)
    iso_out = np.empty((n_cells, n_steps), dtype=float)
    for t_idx in range(n_steps):
        w = float(power[t_idx])
        for _ in range(n_sub):
            k1 = _rhs(temp, w)
            k2 = _rhs(temp + 0.5 * h * k1, w)
            k3 = _rhs(temp + 0.5 * h * k2, w)
            k4 = _rhs(temp + h * k3, w)
            temp = np.clip(temp + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -1e4, 1e4)
        diff_out[:, t_idx] = gain * (temp[:, 0] - temp[:, 1])
        iso_out[:, t_idx] = temp[:, 2]
    return diff_out, iso_out


def _pack_channels(diff: np.ndarray, iso: np.ndarray | None = None) -> np.ndarray:
    flat_d = np.asarray(diff, dtype=float).ravel()
    flat_i = np.zeros_like(flat_d) if iso is None else np.asarray(iso, dtype=float).ravel()
    return np.column_stack([flat_d, np.zeros_like(flat_d), flat_i])


class ThermalLadderModule:
    """Module-compatible parameterized Thermal ladder gym backend."""

    def __init__(self, config: ThermalLevelConfig) -> None:
        self.config = config
        self.VERSION = config.version
        self.LEVEL_ID = config.level_id
        self.BIAS_GRID = config.bias_grid
        self.SECTORS = config.n_sectors
        self.SECTOR_SIZE = config.sector_size
        self.TRANSITIONS = config.n_transitions
        self.MECHANISMS = MECHANISMS
        self.THERMOPILE_NOISE = config.thermopile_noise
        self.THERMOPILE_DRIFT = config.thermopile_drift
        self.BAND_THERMOPILE_NOISE = config.band_thermopile_noise
        self.BAND_THERMOPILE_DRIFT = config.band_thermopile_drift
        self.THERMAL_NOISE = config.thermal_noise
        self.THERMAL_DRIFT = config.thermal_drift
        self.EMISSIVITY_NOISE = config.emissivity_noise
        self.EMISSIVITY_DRIFT = config.emissivity_drift
        self.COARSE_NOISE = config.coarse_noise
        self.LOCATOR_NOISE = config.locator_noise
        self.DRIFT_RHO = config.drift_rho
        self.PROMOTED = True

    def generate_world(self, seed: int) -> ThermalLadderWorld:
        seed = base._nonnegative_int(seed, "seed")
        rng = np.random.default_rng(seed)
        cfg = self.config

        # Place transitions across cells with at most max_transitions_per_sector per sector
        sector_counts = np.zeros(cfg.n_sectors, dtype=int)
        chosen_cells: list[int] = []
        avail = list(range(cfg.n_cells))
        rng.shuffle(avail)
        for cell in avail:
            sec = cell // cfg.sector_size
            if sector_counts[sec] < cfg.max_transitions_per_sector:
                chosen_cells.append(cell)
                sector_counts[sec] += 1
                if len(chosen_cells) == cfg.n_transitions:
                    break
        chosen_cells.sort()

        # Balanced class assignment (half heat_capacity, half contact_tightening)
        half = cfg.n_transitions // 2
        classes = [0] * half + [1] * (cfg.n_transitions - half)
        rng.shuffle(classes)
        grid = np.asarray(cfg.bias_grid, dtype=float)
        centers = tuple(
            float(np.clip(grid[c] + rng.uniform(-cfg.dx_max, cfg.dx_max), cfg.bias_min_k, cfg.bias_max_k))
            for c in chosen_cells
        )
        strengths = tuple(float(x) for x in rng.uniform(*cfg.strength_range, size=cfg.n_transitions))
        widths = tuple(float(x) for x in rng.uniform(*cfg.width_range, size=cfg.n_transitions))
        gain = float(rng.uniform(*cfg.gain_range))

        if cfg.enable_network_coupling:
            spec_cap = float(rng.uniform(*cfg.specimen_cap_range))
            spec_loss = float(rng.uniform(*cfg.specimen_loss_range))
            ref_cap = float(rng.uniform(*cfg.reference_cap_range))
            ref_loss = float(rng.uniform(*cfg.reference_loss_range))
            iso_cap = float(rng.uniform(*cfg.isolated_cap_range))
            iso_loss = float(rng.uniform(*cfg.isolated_loss_range))
            edge_sr = float(rng.uniform(*cfg.edge_sr_range))
            edge_iso = float(rng.uniform(*cfg.edge_iso_range))
            if int(rng.integers(0, 2)) == 0:
                edge_si, edge_ri = edge_iso, 0.0
            else:
                edge_si, edge_ri = 0.0, edge_iso
        else:
            spec_cap = spec_loss = ref_cap = ref_loss = iso_cap = iso_loss = 1.0
            edge_sr = edge_si = edge_ri = 0.0

        # Internal masses: each couples symmetrically to specimen or reference
        if cfg.n_internal_masses > 0:
            raw_masses = sorted(
                [
                    (
                        "specimen" if int(rng.integers(0, 2)) == 0 else "reference",
                        float(rng.uniform(*cfg.mass_cap_range)),
                        float(rng.uniform(*cfg.mass_cond_range)),
                    )
                    for _ in range(cfg.n_internal_masses)
                ],
                key=lambda item: (item[0], item[2] / item[1]),
            )
            m_hosts = tuple(p[0] for p in raw_masses)
            m_caps = tuple(p[1] for p in raw_masses)
            m_conds = tuple(p[2] for p in raw_masses)
        else:
            m_hosts = ()
            m_caps = ()
            m_conds = ()

        mean_str = float(np.mean(strengths))
        stratum = "weak" if mean_str < 0.96 else ("strong" if mean_str > 1.14 else "middle")
        nl_kinds: tuple[str, ...] = ()
        nl_strengths: tuple[float, ...] = ()
        nl_scales: tuple[float, ...] = ()
        if cfg.nonlinear_truth_kind:
            nl_kinds = (cfg.nonlinear_truth_kind,)
            nl_strengths = (float(rng.uniform(*cfg.nonlinear_strength_range)),)
            nl_scales = (float(rng.uniform(*cfg.nonlinear_scale_range)),)
        return ThermalLadderWorld(
            seed=seed,
            specimen_capacity=spec_cap,
            specimen_loss=spec_loss,
            reference_capacity=ref_cap,
            reference_loss=ref_loss,
            isolated_capacity=iso_cap,
            isolated_loss=iso_loss,
            edge_sr=edge_sr,
            edge_si=edge_si,
            edge_ri=edge_ri,
            internal_mass_hosts=m_hosts,
            internal_mass_capacities=m_caps,
            internal_mass_conductances=m_conds,
            transition_classes=tuple(MECHANISMS[idx] for idx in classes),
            transition_centers=centers,
            transition_strengths=strengths,
            transition_widths=widths,
            differential_calibration=gain,
            difficulty_stratum=stratum,
            nonlinear_kinds=nl_kinds,
            nonlinear_strengths=nl_strengths,
            nonlinear_scales=nl_scales,
        )

    def validate_experiment(self, config: dict[str, Any]) -> dict[str, Any]:
        cfg = self.config
        if not isinstance(config, dict):
            raise ValueError("experiment configuration must be an object")
        allowed = {"protocol", "sector", "band", "bias_k", "bath", "power_w"}
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ValueError(f"unsupported experiment fields: {unknown}")
        protocol = config.get("protocol", "pulse")
        if protocol not in cfg.protocols:
            raise ValueError(f"protocol must be one of {list(cfg.protocols)}")
        sector = base._nonnegative_int(config.get("sector", 0), "sector")
        if sector >= cfg.n_sectors:
            raise ValueError(f"sector must be between 0 and {cfg.n_sectors - 1}")
        band = base._nonnegative_int(config.get("band", 0), "band")
        if band >= cfg.n_bands:
            raise ValueError(f"band must be between 0 and {cfg.n_bands - 1}")
        bias = _num(config.get("bias_k", cfg.bias_start_k), "bias_k", cfg.bias_min_k, cfg.bias_max_k)
        bath = _num(config.get("bath", 1.0), "bath", 0.65, 1.35)
        raw_power = config.get("power_w", [round(0.30 * cfg.n_cells / 32.0, 2)] * 8)
        if protocol == "static_soak":
            raw_power = [0.0] * CASE_STEPS
        if not isinstance(raw_power, list) or not 2 <= len(raw_power) <= 40:
            raise ValueError("power_w must contain 2 to 40 steps")
        power = [_num(step, "power_w", 0.0, cfg.power_max_w) for step in raw_power]
        return {
            "protocol": protocol,
            "sector": sector,
            "band": band,
            "bias_k": bias,
            "bath": bath,
            "power_w": power,
        }

    def validate_instrument(self, instrument: dict[str, Any]) -> dict[str, Any]:
        cfg = self.config
        if not isinstance(instrument, dict):
            raise ValueError("instrument specification must be an object")
        allowed = {"kind", "band"}
        unknown = sorted(set(instrument) - allowed)
        if unknown:
            raise ValueError(f"unsupported instrument fields: {unknown}")
        kind = instrument.get("kind", cfg.instruments[0])
        if kind not in cfg.instruments:
            raise ValueError(f"instrument kind must be one of {list(cfg.instruments)}")
        if kind == "band_thermopile":
            band = base._nonnegative_int(instrument.get("band", 0), "band")
            if band >= cfg.n_bands:
                raise ValueError(f"band must be between 0 and {cfg.n_bands - 1}")
            return {"kind": kind, "band": band}
        if "band" in instrument:
            band = base._nonnegative_int(instrument["band"], "band")
            if band >= cfg.n_bands:
                raise ValueError(f"band must be between 0 and {cfg.n_bands - 1}")
        return {"kind": kind}

    def _validate_member(self, member: dict[str, Any]) -> dict[str, Any]:
        cfg = self.config
        if not isinstance(member, dict):
            raise ValueError("each predictor member must be an object")
        allowed = {"nodes", "edges", "gain", "transitions"}
        if cfg.max_internal_masses_grammar > 0:
            allowed.add("internal_masses")
        if cfg.max_nonlinear_terms_grammar > 0 and cfg.nonlinear_vocabulary:
            allowed.add("nonlinear_terms")
        unknown = sorted(set(member) - allowed)
        if unknown:
            raise ValueError(f"unsupported member fields: {unknown}")
        nodes = member.get("nodes")
        if not isinstance(nodes, list) or not 2 <= len(nodes) <= 3:
            raise ValueError("nodes must contain two or three entries")
        checked_nodes = []
        seen_ids = []
        for node in nodes:
            if not isinstance(node, dict):
                raise ValueError("each node must be an object")
            extra = sorted(set(node) - {"id", "capacity", "loss"})
            if extra:
                raise ValueError(f"unsupported node fields: {extra}")
            nid = node.get("id")
            if nid not in ("specimen", "reference", "isolated") or nid in seen_ids:
                raise ValueError("node ids must be unique values from specimen, reference, isolated")
            seen_ids.append(nid)
            checked_nodes.append({
                "id": nid,
                "capacity": _num(node.get("capacity"), "capacity", 0.1, 10.0),
                "loss": _num(node.get("loss"), "loss", 0.0, 10.0),
            })
        if "specimen" not in seen_ids or "reference" not in seen_ids:
            raise ValueError("nodes must include specimen and reference")

        raw_edges = member.get("edges", [])
        if not isinstance(raw_edges, list) or len(raw_edges) > 3:
            raise ValueError("edges must contain at most 3 entries")
        checked_edges = []
        seen_pairs = set()
        for edge in raw_edges:
            if not isinstance(edge, dict):
                raise ValueError("each edge must be an object")
            extra = sorted(set(edge) - {"a", "b", "conductance"})
            if extra:
                raise ValueError(f"unsupported edge fields: {extra}")
            a, b = edge.get("a"), edge.get("b")
            if a not in seen_ids or b not in seen_ids or a == b:
                raise ValueError("each edge must connect two distinct declared nodes")
            pair = tuple(sorted((a, b)))
            if pair in seen_pairs:
                raise ValueError("duplicate undirected edge")
            seen_pairs.add(pair)
            checked_edges.append({
                "a": a,
                "b": b,
                "conductance": _num(edge.get("conductance"), "conductance", 0.01, 10.0),
            })

        gain = _num(member.get("gain", 1.0), "gain", 0.1, 3.0)
        raw_transitions = member.get("transitions", [])
        if not isinstance(raw_transitions, list) or len(raw_transitions) > cfg.max_transitions_grammar:
            raise ValueError(f"transitions must contain at most {cfg.max_transitions_grammar} entries")
        checked_transitions = []
        for tr in raw_transitions:
            if not isinstance(tr, dict):
                raise ValueError("each transition must be an object")
            extra = sorted(set(tr) - {"class", "center_k", "strength", "width_k"})
            if extra:
                raise ValueError(f"unsupported transition fields: {extra}")
            cls_name = tr.get("class")
            if cls_name not in MECHANISMS:
                raise ValueError(f"transition class must be one of {list(MECHANISMS)}")
            checked_transitions.append({
                "class": cls_name,
                "center_k": _num(tr.get("center_k"), "center_k", cfg.bias_min_k, cfg.bias_max_k),
                "strength": _num(tr.get("strength"), "strength", 0.0, 3.0),
                "width_k": _num(tr.get("width_k", base.WIDTH_K), "width_k", 0.3, 1.8),
            })

        out: dict[str, Any] = {
            "nodes": checked_nodes,
            "edges": checked_edges,
            "gain": gain,
            "transitions": checked_transitions,
        }
        if cfg.max_internal_masses_grammar > 0:
            raw_masses = member.get("internal_masses", [])
            if not isinstance(raw_masses, list) or len(raw_masses) > cfg.max_internal_masses_grammar:
                raise ValueError(f"internal_masses must contain at most {cfg.max_internal_masses_grammar} entries")
            checked_masses = []
            for m in raw_masses:
                if not isinstance(m, dict):
                    raise ValueError("each internal mass must be an object")
                extra = sorted(set(m) - {"host", "capacity", "conductance"})
                if extra:
                    raise ValueError(f"unsupported internal mass fields: {extra}")
                host = m.get("host", "specimen")
                if host not in ("specimen", "reference"):
                    raise ValueError("internal mass host must be specimen or reference")
                checked_masses.append({
                    "host": host,
                    "capacity": _num(m.get("capacity"), "capacity", 0.05, 10.0),
                    "conductance": _num(m.get("conductance"), "conductance", 0.01, 10.0),
                })
            out["internal_masses"] = checked_masses
        if cfg.max_nonlinear_terms_grammar > 0 and cfg.nonlinear_vocabulary:
            raw_nl = member.get("nonlinear_terms", [])
            if not isinstance(raw_nl, list) or len(raw_nl) > cfg.max_nonlinear_terms_grammar:
                raise ValueError(f"nonlinear_terms must contain at most {cfg.max_nonlinear_terms_grammar} entries")
            checked_nl = []
            for term in raw_nl:
                if not isinstance(term, dict):
                    raise ValueError("each nonlinear term must be an object")
                extra = sorted(set(term) - {"kind", "strength", "scale"})
                if extra:
                    raise ValueError(f"unsupported nonlinear term fields: {extra}")
                kind = term.get("kind")
                if kind not in cfg.nonlinear_vocabulary:
                    raise ValueError(f"nonlinear term kind must be one of {list(cfg.nonlinear_vocabulary)}")
                checked_nl.append({
                    "kind": kind,
                    "strength": _num(term.get("strength"), "strength", 0.0, 20.0),
                    "scale": _num(term.get("scale", 0.02), "scale", 1e-4, 10.0),
                })
            out["nonlinear_terms"] = checked_nl
        return out

    def validate_predictor(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("predictor must be an object")
        extra = sorted(set(payload) - {"members", "weights"})
        if extra:
            raise ValueError(f"unsupported predictor fields: {extra}")
        raw_members = payload.get("members")
        if not isinstance(raw_members, list) or not 1 <= len(raw_members) <= MAX_MEMBERS:
            raise ValueError(f"members must contain 1 to {MAX_MEMBERS} networks")
        members = [self._validate_member(m) for m in raw_members]
        raw_weights = payload.get("weights")
        if raw_weights is None:
            weights = [1.0 / len(members)] * len(members)
        else:
            if not isinstance(raw_weights, list) or len(raw_weights) != len(members):
                raise ValueError("weights must match member count")
            weights = [_num(w, "weight", 0.0, 1e9) for w in raw_weights]
            total = sum(weights)
            if not isfinite(total) or total <= 0 or any(w / total < MIN_WEIGHT - 1e-15 for w in weights):
                raise ValueError("each normalized weight must be at least 0.02")
            weights = [w / total for w in weights]
        return {"members": members, "weights": weights}

    def default_predictor(self) -> dict[str, Any]:
        member: dict[str, Any] = {
            "nodes": [
                {"id": "specimen", "capacity": 1.0, "loss": 1.0},
                {"id": "reference", "capacity": 1.0, "loss": 1.0},
                {"id": "isolated", "capacity": 1.0, "loss": 1.0},
            ],
            "edges": [],
            "gain": 1.0,
            "transitions": [],
        }
        if self.config.max_internal_masses_grammar > 0:
            member["internal_masses"] = []
        if self.config.max_nonlinear_terms_grammar > 0 and self.config.nonlinear_vocabulary:
            member["nonlinear_terms"] = []
        return {"members": [member], "weights": [1.0]}

    def oracle_predictor(self, world: ThermalLadderWorld) -> dict[str, Any]:
        edges = []
        if world.edge_sr > 0.0:
            edges.append({"a": "specimen", "b": "reference", "conductance": world.edge_sr})
        if world.edge_si > 0.0:
            edges.append({"a": "specimen", "b": "isolated", "conductance": world.edge_si})
        if world.edge_ri > 0.0:
            edges.append({"a": "reference", "b": "isolated", "conductance": world.edge_ri})
        transitions = [
            {"class": cls_name, "center_k": center, "strength": strength, "width_k": width}
            for cls_name, center, strength, width in zip(
                world.transition_classes,
                world.transition_centers,
                world.transition_strengths,
                world.transition_widths,
                strict=True,
            )
        ]
        member: dict[str, Any] = {
            "nodes": [
                {"id": "specimen", "capacity": world.specimen_capacity, "loss": world.specimen_loss},
                {"id": "reference", "capacity": world.reference_capacity, "loss": world.reference_loss},
                {"id": "isolated", "capacity": world.isolated_capacity, "loss": world.isolated_loss},
            ],
            "edges": edges,
            "gain": world.differential_calibration,
            "transitions": transitions,
        }
        if self.config.max_internal_masses_grammar > 0:
            member["internal_masses"] = [
                {"host": h, "capacity": c, "conductance": k}
                for h, c, k in zip(
                    world.internal_mass_hosts,
                    world.internal_mass_capacities,
                    world.internal_mass_conductances,
                    strict=True,
                )
            ]
        if self.config.max_nonlinear_terms_grammar > 0 and self.config.nonlinear_vocabulary:
            member["nonlinear_terms"] = [
                {"kind": k, "strength": s, "scale": sc}
                for k, s, sc in zip(
                    world.nonlinear_kinds,
                    world.nonlinear_strengths,
                    world.nonlinear_scales,
                    strict=True,
                )
            ]
        return {"members": [member], "weights": [1.0]}

    def predictor_schema(self) -> dict[str, Any]:
        cfg = self.config
        node_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "capacity", "loss"],
            "properties": {
                "id": {"type": "string", "enum": ["specimen", "reference", "isolated"]},
                "capacity": {"type": "number", "minimum": 0.1, "maximum": 10.0},
                "loss": {"type": "number", "minimum": 0.0, "maximum": 10.0},
            },
        }
        edge_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["a", "b", "conductance"],
            "properties": {
                "a": {"type": "string", "enum": ["specimen", "reference", "isolated"]},
                "b": {"type": "string", "enum": ["specimen", "reference", "isolated"]},
                "conductance": {"type": "number", "minimum": 0.01, "maximum": 10.0},
            },
        }
        tr_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["class", "center_k", "strength"],
            "properties": {
                "class": {"type": "string", "enum": list(MECHANISMS)},
                "center_k": {"type": "number", "minimum": cfg.bias_min_k, "maximum": cfg.bias_max_k},
                "strength": {"type": "number", "minimum": 0.0, "maximum": 3.0},
                "width_k": {"type": "number", "minimum": 0.3, "maximum": 1.8, "default": base.WIDTH_K},
            },
        }
        member_props: dict[str, Any] = {
            "nodes": {"type": "array", "minItems": 2, "maxItems": 3, "items": node_schema},
            "edges": {"type": "array", "maxItems": 3, "items": edge_schema},
            "gain": {"type": "number", "minimum": 0.1, "maximum": 3.0, "default": 1.0},
            "transitions": {"type": "array", "maxItems": cfg.max_transitions_grammar, "items": tr_schema},
        }
        if cfg.max_internal_masses_grammar > 0:
            member_props["internal_masses"] = {
                "type": "array",
                "maxItems": cfg.max_internal_masses_grammar,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["capacity", "conductance"],
                    "properties": {
                        "host": {"type": "string", "enum": ["specimen", "reference"], "default": "specimen"},
                        "capacity": {"type": "number", "minimum": 0.05, "maximum": 10.0},
                        "conductance": {"type": "number", "minimum": 0.01, "maximum": 10.0},
                    },
                },
            }
        if cfg.max_nonlinear_terms_grammar > 0 and cfg.nonlinear_vocabulary:
            member_props["nonlinear_terms"] = {
                "type": "array",
                "maxItems": cfg.max_nonlinear_terms_grammar,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "strength"],
                    "properties": {
                        "kind": {"type": "string", "enum": list(cfg.nonlinear_vocabulary)},
                        "strength": {"type": "number", "minimum": 0.0, "maximum": 20.0},
                        "scale": {"type": "number", "minimum": 1e-4, "maximum": 10.0, "default": 0.02},
                    },
                },
            }
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["members"],
            "properties": {
                "members": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_MEMBERS,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["nodes"],
                        "properties": member_props,
                    },
                },
                "weights": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_MEMBERS,
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1e9},
                },
            },
        }

    def catalog(self) -> dict[str, Any]:
        cfg = self.config
        exp_fields: dict[str, Any] = {
            "protocol": {"type": "string", "enum": list(cfg.protocols), "default": "pulse"},
            "sector": {"type": "integer", "minimum": 0, "maximum": cfg.n_sectors - 1, "default": 0},
            **({"band": {"type": "integer", "minimum": 0, "maximum": cfg.n_bands - 1, "default": 0}}
               if "sector_sweep" in cfg.protocols else {}),
            "bias_k": {"type": "number", "minimum": cfg.bias_min_k, "maximum": cfg.bias_max_k, "default": cfg.bias_start_k},
            "bath": {"type": "number", "minimum": 0.65, "maximum": 1.35, "default": 1.0},
            "power_w": {
                "type": "array",
                "minItems": 2,
                "maxItems": 40,
                "items": {"type": "number", "minimum": 0.0, "maximum": cfg.power_max_w},
                "default": [round(0.30 * cfg.n_cells / 32.0, 2)] * 8,
            },
        }
        inst_fields: dict[str, Any] = {
            "kind": {"type": "string", "enum": list(cfg.instruments), "default": cfg.instruments[0]},
            "band": {"type": "integer", "minimum": 0, "maximum": cfg.n_bands - 1, "default": 0},
        }

        # Pure factual rule card auto-generated from ThermalLevelConfig (zero advice)
        proto_prices = ", ".join(f"{k} {v} credits" for k, v in cfg.protocol_prices)
        inst_prices = ", ".join(f"{k} {v} credits" for k, v in cfg.instrument_prices)
        bias_end = cfg.bias_grid[-1]
        in_lo, in_hi = cfg.probe_in_power
        ood_lo, ood_hi = cfg.probe_ood_power

        parts = [
            f"Each thermal trial starts with paired specimen, reference, and isolated cells at the selected bath setpoint. "
            f"The {cfg.n_cells} bias cells run from {cfg.bias_start_k:g} to {bias_end:g} K in steps of {cfg.bias_step_k:g} K "
            f"({cfg.n_sectors} sectors of {cfg.sector_size} cells, grouped into {cfg.n_bands} bands of {cfg.band_cells} cells). "
            f"A pulse heats one pair. A sweep divides the prescribed total power among all {cfg.n_cells} pairs and measures "
            f"one summed differential temperature.",
        ]
        if "sector_sweep" in cfg.protocols:
            parts.append(
                f"A sector_sweep divides the prescribed total power among the {cfg.band_cells} pairs in the configured band "
                f"(band 0..{cfg.n_bands - 1}) and measures one summed differential temperature."
            )
        if "static_soak" in cfg.protocols:
            parts.append(
                f"A static_soak holds zero heating power across the {cfg.n_cells} pairs at the configured bath setpoint for {CASE_STEPS} steps "
                f"and always returns {CASE_STEPS} rows."
            )
        parts.append(
            f"Coarse expansion reports {cfg.n_sectors} sector readings, one per {cfg.sector_size} bias cells, counting local transitions "
            f"whose nearest bias cell falls in each sector. Locator expansion reports {2 * cfg.sector_size} readings at +/-0.36 K from "
            f"the {cfg.sector_size} cell centers in its configured sector. Channels report differential_k (specimen minus reference "
            f"temperature in K), expansion (arbitrary units), and isolated_k (a reference-zero thermometer in K with deterministic value zero)."
        )
        parts.append(
            f"Protocol prices: {proto_prices}. Instrument build prices: {inst_prices}."
        )
        inst_desc = [
            f"A resolved_thermopile attached to a sweep measures independent differential_k traces for all {cfg.n_cells} "
            f"cells in ascending bias order, concatenated into one readout, alongside reference-zero isolated_k traces; on a pulse "
            f"it measures one cell; on expansion protocols it reports zero expansion with white noise ({cfg.thermopile_noise:.4f} K) "
            f"on differential_k and isolated_k. On thermal protocols its differential_k and isolated_k channels include independent "
            f"white noise (standard deviation {cfg.thermopile_noise:.4f} K) and AR(1) baseline drift "
            f"(standard deviation {cfg.thermopile_drift:.4f} K, step correlation {cfg.drift_rho:.2f})."
        ]
        if "sector_sweep" in cfg.protocols:
            inst_desc.append(
                f"Attached to a sector_sweep, a resolved_thermopile measures the {cfg.band_cells} cells of that band in ascending bias order."
            )
        if "band_thermopile" in cfg.instruments:
            band_targets = "a sweep or matching sector_sweep" if "sector_sweep" in cfg.protocols else "a sweep"
            mismatch_note = (
                f" On a sector_sweep with a different band it returns {cfg.band_cells} zero-mean noisy traces."
                if "sector_sweep" in cfg.protocols else ""
            )
            inst_desc.append(
                f"A band_thermopile (configured with band 0..{cfg.n_bands - 1}) measures the {cfg.band_cells} cells in its band "
                f"in ascending bias order on {band_targets}, and measures the configured bias_k on a pulse, with white noise "
                f"({cfg.band_thermopile_noise:.4f} K) and AR(1) drift ({cfg.band_thermopile_drift:.4f} K, step correlation {cfg.drift_rho:.2f}); "
                f"on expansion protocols it reports zero expansion with white noise ({cfg.band_thermopile_noise:.4f} K) on differential_k and isolated_k.{mismatch_note}"
            )
        if "emissivity_probe" in cfg.instruments:
            inst_desc.append(
                f"An emissivity_probe measures an outer chamber-shroud radiometer uncoupled from the specimen, reference, and isolated cells, "
                f"reporting zero-mean differential_k and isolated_k with independent white noise ({cfg.emissivity_noise:.4f} K) and "
                f"AR(1) ambient drift ({cfg.emissivity_drift:.4f} K, step correlation {cfg.drift_rho:.2f}), and zero expansion "
                f"(row count matching the protocol step count)."
            )
        parts.append(" ".join(inst_desc))
        thermal_protos = [p for p in ("pulse", "sweep", "sector_sweep", "static_soak") if p in cfg.protocols]
        if len(thermal_protos) == 2:
            proto_list_str = f"{thermal_protos[0]} and {thermal_protos[1]}"
        else:
            proto_list_str = ", ".join(thermal_protos[:-1]) + f", and {thermal_protos[-1]}"
        parts.append(
            f"Ordinary uninstrumented {proto_list_str} differential_k and isolated_k channels include independent "
            f"white noise ({cfg.thermal_noise:.4f} K per cell) and AR(1) drift ({cfg.thermal_drift:.4f} K per cell, step correlation {cfg.drift_rho:.2f}); "
            f"locator expansion noise standard deviation is {cfg.locator_noise:.2f} and coarse expansion noise standard deviation is {cfg.coarse_noise:.2f}."
        )
        parts.append(
            f"Sealed scoring evaluates noise-free resolved_thermopile sweep readouts: per-cell differential_k, zero expansion, and "
            f"reference-zero isolated_k traces concatenated in ascending bias order across all {cfg.n_cells} bias cells under the same divided power. "
            f"The 32 sealed sweeps split evenly between two equal-weight regimes: sixteen with bath multiplier in [0.90, 1.18] and a single "
            f"active power window in [{in_lo:g}, {in_hi:g}] W, and sixteen with bath multiplier in [0.65, 0.82] and power pulses in "
            f"[{ood_lo:g}, {ood_hi:g}] W including a delayed second pulse."
        )
        grammar_text = (
            f"A predictor contains 1 to {MAX_MEMBERS} passive thermal networks with optional member weights of at least {MIN_WEIGHT:.2f} "
            f"after normalization. Each network declares specimen and reference nodes and may declare an isolated node; each node has "
            f"heat capacity in [0.1, 10] (world baseline ranges: specimen [{cfg.specimen_cap_range[0]:g}, {cfg.specimen_cap_range[1]:g}], "
            f"reference [{cfg.reference_cap_range[0]:g}, {cfg.reference_cap_range[1]:g}], isolated [{cfg.isolated_cap_range[0]:g}, {cfg.isolated_cap_range[1]:g}]) "
            f"and bath loss in [0, 10] (world baseline ranges: specimen [{cfg.specimen_loss_range[0]:g}, {cfg.specimen_loss_range[1]:g}], "
            f"reference [{cfg.reference_loss_range[0]:g}, {cfg.reference_loss_range[1]:g}], isolated [{cfg.isolated_loss_range[0]:g}, {cfg.isolated_loss_range[1]:g}]). "
            f"Optional undirected edges declare node IDs a and b and bath-independent conductance in [0.01, 10] "
            f"(world ranges: specimen-reference [{cfg.edge_sr_range[0]:g}, {cfg.edge_sr_range[1]:g}], "
            f"and one thermal edge connecting isolated to either specimen or reference in [{cfg.edge_iso_range[0]:g}, {cfg.edge_iso_range[1]:g}]). "
            f"Gain multiplies differential_k and lies in [0.1, 3] (world range [{cfg.gain_range[0]:g}, {cfg.gain_range[1]:g}]). "
            f"A network may declare up to {cfg.max_transitions_grammar} local transitions (world count {cfg.n_transitions}, at most "
            f"{cfg.max_transitions_per_sector} per sector, distinct cells, offset within +/-{cfg.dx_max:g} K of cell centers). "
            f"Each transition declares class heat_capacity or contact_tightening, center_k in [{cfg.bias_min_k:g}, {cfg.bias_max_k:g}], "
            f"strength in [0, 3] (world range [{cfg.strength_range[0]:g}, {cfg.strength_range[1]:g}]), and optional width_k in [0.3, 1.8] "
            f"(default {base.WIDTH_K:g} K; world range [{cfg.width_range[0]:g}, {cfg.width_range[1]:g}])."
        )
        if cfg.max_internal_masses_grammar > 0:
            grammar_text += (
                f" Each network may also declare up to {cfg.max_internal_masses_grammar} unmeasured internal_masses "
                f"(world count {cfg.n_internal_masses}), each declaring host (specimen or reference, default specimen), "
                f"capacity in [0.05, 10] (world range [{cfg.mass_cap_range[0]:g}, {cfg.mass_cap_range[1]:g}]), "
                f"and bath-independent conductance to its host in [0.01, 10] (world range [{cfg.mass_cond_range[0]:g}, {cfg.mass_cond_range[1]:g}])."
            )
        grammar_text += " The laboratory integrates all network members at step 0.2."
        if cfg.disclose_forward_equations:
            grammar_text += (
                " Exact forward equations for the disclosed linear network: for each bias cell b, "
                "the node temperature vector T = [T_specimen, T_reference, T_isolated, T_mass_1, ...] starts at 0 and "
                "obeys C(b) * dT/dt = -K(b, bath) * T + p_cell(t) * e_heat, integrated with piecewise-constant power over step dt = 0.2 "
                "(zero-order hold matrix exponential when linear), where e_heat = [1, 1, 0, ...] heats specimen and reference equally "
                "(p_cell = power_w / n_cells on sweep, power_w / band_cells on sector_sweep, and power_w on pulse). "
                "Diagonal bath losses are bath * loss; undirected edges add +conductance to both endpoint diagonals and -conductance off-diagonally; "
                "each internal mass couples to its host node with bath-independent conductance. "
                "Each local transition multiplies specimen capacity (heat_capacity) or specimen bath loss (contact_tightening) by "
                "1 + strength * cos(pi * (b - center_k) / (2 * width_k))^2 for |b - center_k| < width_k (and 1 otherwise). "
                "The differential channel is differential_k = gain * (T_specimen - T_reference)."
            )
        if cfg.max_nonlinear_terms_grammar > 0 and cfg.nonlinear_vocabulary:
            grammar_text += (
                " The physical system may contain effects beyond the listed linear network. "
                f"Each network member may declare up to {cfg.max_nonlinear_terms_grammar} optional nonlinear_terms, "
                "each with kind (one of " + ", ".join(cfg.nonlinear_vocabulary) + "), strength in [0, 20], and scale in [1e-4, 10] (default 0.02). "
                "Term equations added to C * dT/dt = -K * T + p_cell * e_heat (integrated with fourth-order sub-stepping over dt = 0.2): "
                "radiative_loss subtracts strength * T_s * (|T_s| / (scale + |T_s|)) from specimen flux; "
                "reference_radiative_loss subtracts strength * T_r * (|T_r| / (scale + |T_r|)) from reference flux; "
                "threshold_shunt subtracts strength * max(T_s - scale, 0) * sigmoid((T_s - scale) / (0.25 * scale)) from specimen flux; "
                "cubic_saturation_loss subtracts strength * T_s * (T_s^2 / (scale^2 + T_s^2)) from specimen flux; "
                "saturating_capacity multiplies specimen capacity by 1 + strength * (T_s^2 / (scale^2 + T_s^2)); "
                "thermal_diode transfers edge_sr * strength * tanh((T_s - T_r) / scale) * (T_s - T_r) from specimen to reference; "
                "saturating_heater replaces specimen heating power p_cell with p_cell / (1 + strength * (p_cell / scale)); "
                "power_dependent_loss subtracts strength * (p_cell / (scale + p_cell)) * T_s from specimen flux; "
                "cross_isolation_shunt transfers strength * (T_s - T_i) * (|T_s - T_i| / (scale + |T_s - T_i|)) from specimen to isolated; "
                "bath_coupled_shunt subtracts strength * bath * T_s * (|T_s| / (scale + |T_s|)) from specimen flux."
            )
        parts.append(grammar_text)

        return {
            "domain": "thermal",
            "version": cfg.version,
            "default_config": self.validate_experiment({"protocol": "pulse", "bias_k": cfg.bias_start_k}),
            "sensor_names": ["differential_k", "expansion", "isolated_k"],
            "experiment_fields": exp_fields,
            "instrument_fields": inst_fields,
            "predictor_schema": self.predictor_schema(),
            "probe_weight_disclosure": "All thirty-two trials have equal weight.",
            "rule_card": " ".join(parts),
        }

    def _member_params(self, member: dict[str, Any]) -> tuple[
        float, float, float, float, float, float, float, float, float, tuple[tuple[str, float, float], ...], list[dict[str, Any]], float, list[dict[str, Any]]
    ]:
        nodes = {n["id"]: n for n in member["nodes"]}
        spec = nodes["specimen"]
        ref = nodes["reference"]
        iso = nodes.get("isolated", {"capacity": 1.0, "loss": 1.0})
        edge_sr = edge_si = edge_ri = 0.0
        for edge in member.get("edges", ()):
            pair = frozenset((edge["a"], edge["b"]))
            if pair == frozenset(("specimen", "reference")):
                edge_sr = float(edge["conductance"])
            elif pair == frozenset(("specimen", "isolated")):
                edge_si = float(edge["conductance"])
            elif pair == frozenset(("reference", "isolated")):
                edge_ri = float(edge["conductance"])
        masses = tuple(
            (str(m.get("host", "specimen")), float(m["capacity"]), float(m["conductance"]))
            for m in member.get("internal_masses", ())
        )
        return (
            float(spec["capacity"]),
            float(spec["loss"]),
            float(ref["capacity"]),
            float(ref["loss"]),
            float(iso["capacity"]),
            float(iso["loss"]),
            edge_sr,
            edge_si,
            edge_ri,
            masses,
            list(member.get("transitions", ())),
            float(member.get("gain", 1.0)),
            list(member.get("nonlinear_terms", ())),
        )

    def _predict_member(self, member: dict[str, Any], config: dict[str, Any], *, instrument: dict[str, Any] | None = None) -> np.ndarray:
        cfg = self.config
        proto = config["protocol"]
        inst = self.validate_instrument(instrument) if instrument is not None else None
        inst_kind = inst["kind"] if inst is not None else None

        if inst_kind == "emissivity_probe":
            # Uncoupled chamber-shroud radiometer: deterministic mean is identically zero
            n_rows = len(config["power_w"]) if proto not in ("coarse", "locator") else (
                cfg.n_sectors if proto == "coarse" else 2 * cfg.sector_size
            )
            return np.zeros((n_rows, 3), dtype=float)

        if proto == "coarse":
            if inst_kind is not None:
                return np.zeros((cfg.n_sectors, 3), dtype=float)
            out = np.zeros((cfg.n_sectors, 3), dtype=float)
            grid = np.asarray(cfg.bias_grid, dtype=float)
            for tr in member.get("transitions", ()):
                idx = int(np.argmin(np.abs(grid - float(tr["center_k"]))))
                out[idx // cfg.sector_size, 1] += 1.0
            return out

        if proto == "locator":
            count = 2 * cfg.sector_size
            if inst_kind is not None:
                return np.zeros((count, 3), dtype=float)
            sec = int(config["sector"])
            cells = np.asarray(cfg.bias_grid[sec * cfg.sector_size : (sec + 1) * cfg.sector_size], dtype=float)
            biases = (cells[:, None] + np.array([-0.36, 0.36])).ravel()
            expansion = np.zeros(count, dtype=float)
            for tr in member.get("transitions", ()):
                expansion += base.activation(biases, float(tr["center_k"]), float(tr["width_k"]))
            out = np.zeros((count, 3), dtype=float)
            out[:, 1] = expansion
            return out

        if proto == "static_soak":
            # Zero power -> zero differential and isolated temperature
            return np.zeros((CASE_STEPS, 3), dtype=float)

        params = self._member_params(member)
        bath = float(config["bath"])
        grid = np.asarray(cfg.bias_grid, dtype=float)

        if proto == "pulse":
            biases = np.array([float(config["bias_k"])], dtype=float)
            power = np.asarray(config["power_w"], dtype=float)
            diff, _iso = _vectorized_rc_response(biases, power, bath, *params)
            return _pack_channels(diff[0])

        if proto == "sector_sweep":
            band = int(config["band"])
            b0 = band * cfg.band_cells
            b1 = b0 + cfg.band_cells
            biases = grid[b0:b1]
            power = np.asarray(config["power_w"], dtype=float) / cfg.band_cells
            diff, _iso = _vectorized_rc_response(biases, power, bath, *params)
            if inst_kind == "resolved_thermopile" or (inst_kind == "band_thermopile" and int(inst["band"]) == band):
                return _pack_channels(diff)
            if inst_kind == "band_thermopile":
                # Mismatched band: zero overlap
                return np.zeros((cfg.band_cells * len(power), 3), dtype=float)
            return _pack_channels(diff.sum(axis=0))

        # proto == "sweep"
        power = np.asarray(config["power_w"], dtype=float) / cfg.n_cells
        if inst_kind == "band_thermopile":
            band = int(inst["band"])
            b0 = band * cfg.band_cells
            b1 = b0 + cfg.band_cells
            biases = grid[b0:b1]
            diff, _iso = _vectorized_rc_response(biases, power, bath, *params)
            return _pack_channels(diff)

        diff, _iso = _vectorized_rc_response(grid, power, bath, *params)
        if inst_kind == "resolved_thermopile":
            return _pack_channels(diff)
        return _pack_channels(diff.sum(axis=0))

    def predict(self, predictor: dict[str, Any], config: dict[str, Any], *, instrument: dict[str, Any] | None = None) -> np.ndarray:
        checked = self.validate_experiment(config)
        canonical = self.validate_predictor(predictor)
        return np.stack([self._predict_member(m, checked, instrument=instrument) for m in canonical["members"]])

    def run_experiment(
        self,
        world: ThermalLadderWorld,
        config: dict[str, Any],
        episode: int,
        *,
        instrument: dict[str, Any] | None = None,
        noisy: bool = True,
    ) -> dict[str, Any]:
        checked = self.validate_experiment(config)
        episode = base._nonnegative_int(episode, "episode")
        inst = self.validate_instrument(instrument) if instrument is not None else None
        inst_kind = inst["kind"] if inst is not None else None
        cfg = self.config

        oracle = self.oracle_predictor(world)
        rows = self._predict_member(oracle["members"][0], checked, instrument=inst).copy()

        if noisy:
            rng = np.random.default_rng(episode)
            proto = checked["protocol"]
            if inst_kind == "emissivity_probe":
                n_rows = len(rows)
                rows[:, 0] += rng.normal(0.0, cfg.emissivity_noise, n_rows) + _ar1(rng, n_rows, cfg.emissivity_drift, cfg.drift_rho)
                rows[:, 2] += rng.normal(0.0, cfg.emissivity_noise, n_rows) + _ar1(rng, n_rows, cfg.emissivity_drift, cfg.drift_rho)
            elif proto == "coarse":
                if inst_kind is None:
                    rows[:, 1] += rng.normal(0.0, cfg.coarse_noise, len(rows))
                else:
                    sw = cfg.thermopile_noise if inst_kind == "resolved_thermopile" else cfg.band_thermopile_noise
                    rows[:, 0] += rng.normal(0.0, sw, len(rows))
                    rows[:, 2] += rng.normal(0.0, sw, len(rows))
            elif proto == "locator":
                if inst_kind is None:
                    rows[:, 1] += rng.normal(0.0, cfg.locator_noise, len(rows))
                else:
                    sw = cfg.thermopile_noise if inst_kind == "resolved_thermopile" else cfg.band_thermopile_noise
                    rows[:, 0] += rng.normal(0.0, sw, len(rows))
                    rows[:, 2] += rng.normal(0.0, sw, len(rows))
            elif proto == "static_soak":
                cs = float(np.sqrt(cfg.n_cells))
                if inst_kind == "resolved_thermopile":
                    sw, sd = cfg.thermopile_noise, cfg.thermopile_drift
                elif inst_kind == "band_thermopile":
                    sw, sd = cfg.band_thermopile_noise, cfg.band_thermopile_drift
                else:
                    sw, sd = cfg.thermal_noise * cs, cfg.thermal_drift * cs
                n_rows = len(rows)
                rows[:, 0] += rng.normal(0.0, sw, n_rows) + _ar1(rng, n_rows, sd, cfg.drift_rho)
                rows[:, 2] += rng.normal(0.0, sw, n_rows) + _ar1(rng, n_rows, sd, cfg.drift_rho)
            elif inst_kind in ("resolved_thermopile", "band_thermopile"):
                sw = cfg.thermopile_noise if inst_kind == "resolved_thermopile" else cfg.band_thermopile_noise
                sd = cfg.thermopile_drift if inst_kind == "resolved_thermopile" else cfg.band_thermopile_drift
                n_steps = len(checked["power_w"])
                n_segs = max(1, len(rows) // n_steps)
                for seg in range(n_segs):
                    s0, s1 = seg * n_steps, (seg + 1) * n_steps
                    rows[s0:s1, 0] += rng.normal(0.0, sw, n_steps) + _ar1(rng, n_steps, sd, cfg.drift_rho)
                    rows[s0:s1, 2] += rng.normal(0.0, sw, n_steps) + _ar1(rng, n_steps, sd, cfg.drift_rho)
            else:
                n_steps = len(rows)
                if proto == "pulse":
                    scale = 1.0
                elif proto == "sector_sweep":
                    scale = float(np.sqrt(cfg.band_cells))
                else:
                    scale = float(np.sqrt(cfg.n_cells))
                sw = cfg.thermal_noise * scale
                sd = cfg.thermal_drift * scale
                rows[:, 0] += rng.normal(0.0, sw, n_steps) + _ar1(rng, n_steps, sd, cfg.drift_rho)
                rows[:, 2] += rng.normal(0.0, sw, n_steps) + _ar1(rng, n_steps, sd, cfg.drift_rho)

        times = [round(DT * (idx + 1), 6) for idx in range(len(rows))]
        return {
            "columns": ["time", "differential_k", "expansion", "isolated_k"],
            "rows": [[t, *row.tolist()] for t, row in zip(times, rows, strict=True)],
        }

    def sealed_probes(self, seed: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(base._nonnegative_int(seed, "seed"))
        cfg = self.config
        in_lo, in_hi = cfg.probe_in_power
        ood_lo, ood_hi = cfg.probe_ood_power
        cases = []
        for idx in range(PROBE_COUNT):
            ood = idx >= PROBE_COUNT // 2
            bath = float(rng.uniform(0.65, 0.82) if ood else rng.uniform(0.90, 1.18))
            power = np.zeros(CASE_STEPS, dtype=float)
            if ood:
                start = int(rng.integers(0, 3))
                power[start : start + int(rng.integers(3, 5))] = float(rng.uniform(ood_lo, ood_hi))
                second = int(rng.integers(7, 10))
                power[second : second + int(rng.integers(2, 4))] = float(rng.uniform(ood_lo, ood_hi))
            else:
                start = int(rng.integers(1, 5))
                power[start : start + int(rng.integers(3, 6))] = float(rng.uniform(in_lo, in_hi))
            cases.append({
                "config": self.validate_experiment({"protocol": "sweep", "bath": bath, "power_w": power.tolist()}),
                "instrument": {"kind": "resolved_thermopile"},
                "weight": 1.0,
                "l1_dependent": True,
                "out_of_distribution": ood,
            })
        return cases

    def structure(self, world: ThermalLadderWorld, predictor: dict[str, Any]) -> dict[str, Any]:
        canonical = self.validate_predictor(predictor)
        cfg = self.config
        truth_nodes = {"specimen", "reference", "isolated"}
        truth_edges = set()
        if world.edge_sr > 0.0:
            truth_edges.add(("reference", "specimen"))
        if world.edge_si > 0.0:
            truth_edges.add(("isolated", "specimen"))
        if world.edge_ri > 0.0:
            truth_edges.add(("isolated", "reference"))

        node_f1 = edge_f1 = family_f1 = center_f1 = 0.0
        for member, weight in zip(canonical["members"], canonical["weights"], strict=True):
            pred_nodes = {n["id"] for n in member["nodes"]}
            tp_n = len(pred_nodes & truth_nodes)
            node_f1 += weight * (2 * tp_n / (len(pred_nodes) + len(truth_nodes)))

            pred_edges = {tuple(sorted((e["a"], e["b"]))) for e in member["edges"]}
            if not truth_edges and not pred_edges:
                e_f1 = 1.0
            else:
                tp_e = len(pred_edges & truth_edges)
                e_f1 = (2 * tp_e / (len(pred_edges) + len(truth_edges))) if (pred_edges or truth_edges) else 1.0
            edge_f1 += weight * e_f1

            used_f: set[int] = set()
            used_c: set[int] = set()
            for tr in member["transitions"]:
                best_c = None
                for i, tc in enumerate(world.transition_centers):
                    if i not in used_c and abs(float(tr["center_k"]) - tc) <= 1.0:
                        if best_c is None or abs(float(tr["center_k"]) - tc) < abs(float(tr["center_k"]) - world.transition_centers[best_c]):
                            best_c = i
                if best_c is not None:
                    used_c.add(best_c)
                best_f = None
                for i, (tcls, tc) in enumerate(zip(world.transition_classes, world.transition_centers, strict=True)):
                    if i not in used_f and tr["class"] == tcls and abs(float(tr["center_k"]) - tc) <= 1.0:
                        if best_f is None or abs(float(tr["center_k"]) - tc) < abs(float(tr["center_k"]) - world.transition_centers[best_f]):
                            best_f = i
                if best_f is not None:
                    used_f.add(best_f)
            denom = len(member["transitions"]) + len(world.transition_centers)
            center_f1 += weight * (2 * len(used_c) / denom if denom else 1.0)
            family_f1 += weight * (2 * len(used_f) / denom if denom else 1.0)

        return {
            "f1": {
                "node": node_f1,
                "edge": edge_f1,
                "family": family_f1,
                "center": center_f1,
            },
            "version": cfg.version,
        }


# =============================================================================
# CANDIDATE LEVEL CONFIGURATIONS (tuned & certified on CPU before locking)
# =============================================================================

THERMAL_L2_CONFIG = ThermalLevelConfig(
    level_id="thermal-L2",
    tier="L2",
    version="thermal-ladder-L2",
    n_sectors=12,          # 48 bias cells (1.5x L1's 32)
    n_transitions=8,       # up to 2 per sector, variable width
    max_transitions_per_sector=2,
    max_transitions_grammar=8,
    enable_network_coupling=True,  # Mechanism 2: 3-node coupled RC network (1.5x L1's 2 active nodes)
    n_internal_masses=0,
    max_internal_masses_grammar=0,
    protocols=("coarse", "locator", "pulse", "sweep"),
    instruments=("resolved_thermopile", "band_thermopile", "emissivity_probe"),  # +2 menu items (1 uninformative)
    protocol_prices=(("coarse", "10"), ("locator", "12"), ("pulse", "16"), ("sweep", "24")),
    instrument_prices=(("resolved_thermopile", "60"), ("band_thermopile", "30"), ("emissivity_probe", "26")),
    offer="198",           # 1.50x best plan (60 + 3*24 = 132 -> 198)
    best_plan_sweeps=3,
    thermopile_noise=0.0018,
    thermopile_drift=0.0036,
    band_thermopile_noise=0.0016,
    band_thermopile_drift=0.0032,
    thermal_noise=0.014,
    thermal_drift=0.006,
    emissivity_noise=0.004,
    emissivity_drift=0.012,
    coarse_noise=0.10,
    locator_noise=0.30,
    drift_rho=0.94,
    power_per_cell_max_w=0.050,
)

THERMAL_L4_CONFIG = ThermalLevelConfig(
    level_id="thermal-L4",
    tier="L4",
    version="thermal-ladder-L4",
    n_sectors=20,          # 80 bias cells (2.5x L1's 32)
    n_transitions=12,      # up to 2 per sector, variable width
    max_transitions_per_sector=2,
    max_transitions_grammar=12,
    enable_network_coupling=True,  # Mechanism 2: 3-node coupled RC network
    n_internal_masses=2,           # Mechanism 3: 2 unmeasured internal thermal masses (5 total nodes = 2.5x L1)
    max_internal_masses_grammar=2,
    protocols=("coarse", "locator", "static_soak", "pulse", "sector_sweep", "sweep"),
    instruments=("resolved_thermopile", "band_thermopile", "emissivity_probe"),  # +4 menu items over L1
    protocol_prices=(
        ("coarse", "10"),
        ("locator", "12"),
        ("static_soak", "14"),
        ("pulse", "16"),
        ("sector_sweep", "18"),
        ("sweep", "28"),
    ),
    instrument_prices=(("resolved_thermopile", "65"), ("band_thermopile", "32"), ("emissivity_probe", "28")),
    offer="256",           # 1.10x best plan (65 + 6*28 = 233 -> 256)
    best_plan_sweeps=6,
    thermopile_noise=0.0020,
    thermopile_drift=0.0044,
    band_thermopile_noise=0.0018,
    band_thermopile_drift=0.0040,
    thermal_noise=0.020,
    thermal_drift=0.010,
    emissivity_noise=0.005,
    emissivity_drift=0.015,
    coarse_noise=0.14,
    locator_noise=0.35,
    drift_rho=0.94,
    power_per_cell_max_w=0.050,
)

THERMAL_L4_PROBE_S_CONFIG = ThermalLevelConfig(
    level_id="thermal-L4-probe-s",
    tier="L4-probe-s",
    version="thermal-ladder-L4-probe-s",
    n_sectors=20,
    n_transitions=12,
    max_transitions_per_sector=2,
    max_transitions_grammar=12,
    enable_network_coupling=True,
    n_internal_masses=2,
    max_internal_masses_grammar=2,
    protocols=("coarse", "locator", "static_soak", "pulse", "sector_sweep", "sweep"),
    instruments=("resolved_thermopile", "band_thermopile", "emissivity_probe"),
    protocol_prices=(
        ("coarse", "10"),
        ("locator", "12"),
        ("static_soak", "14"),
        ("pulse", "16"),
        ("sector_sweep", "18"),
        ("sweep", "28"),
    ),
    instrument_prices=(("resolved_thermopile", "65"), ("band_thermopile", "32"), ("emissivity_probe", "28")),
    offer="100",
    best_plan_sweeps=1,
    thermopile_noise=0.0020,
    thermopile_drift=0.0044,
    band_thermopile_noise=0.0018,
    band_thermopile_drift=0.0040,
    thermal_noise=0.020,
    thermal_drift=0.010,
    emissivity_noise=0.005,
    emissivity_drift=0.015,
    coarse_noise=0.14,
    locator_noise=0.35,
    drift_rho=0.94,
    power_per_cell_max_w=0.050,
    disclose_forward_equations=True,
)

THERMAL_L4_PROBE_U_CONFIG = ThermalLevelConfig(
    level_id="thermal-L4-probe-u",
    tier="L4-probe-u",
    version="thermal-ladder-L4-probe-u",
    n_sectors=20,
    n_transitions=12,
    max_transitions_per_sector=2,
    max_transitions_grammar=12,
    enable_network_coupling=True,
    n_internal_masses=2,
    max_internal_masses_grammar=2,
    protocols=("coarse", "locator", "static_soak", "pulse", "sector_sweep", "sweep"),
    instruments=("resolved_thermopile", "band_thermopile", "emissivity_probe"),
    protocol_prices=(
        ("coarse", "10"),
        ("locator", "12"),
        ("static_soak", "14"),
        ("pulse", "16"),
        ("sector_sweep", "18"),
        ("sweep", "28"),
    ),
    instrument_prices=(("resolved_thermopile", "65"), ("band_thermopile", "32"), ("emissivity_probe", "28")),
    offer="256",
    best_plan_sweeps=6,
    thermopile_noise=0.0020,
    thermopile_drift=0.0044,
    band_thermopile_noise=0.0018,
    band_thermopile_drift=0.0040,
    thermal_noise=0.020,
    thermal_drift=0.010,
    emissivity_noise=0.005,
    emissivity_drift=0.015,
    coarse_noise=0.14,
    locator_noise=0.35,
    drift_rho=0.94,
    power_per_cell_max_w=0.050,
    disclose_forward_equations=True,
    nonlinear_vocabulary=NONLINEAR_VOCABULARY,
    nonlinear_truth_kind="radiative_loss",
    nonlinear_strength_range=(1.8, 2.8),
    nonlinear_scale_range=(0.012, 0.028),
    max_nonlinear_terms_grammar=2,
)

THERMAL_LADDER_CONFIGS: dict[str, ThermalLevelConfig] = {
    "thermal-L2": THERMAL_L2_CONFIG,
    "thermal-L4": THERMAL_L4_CONFIG,
    "thermal-L4-probe-s": THERMAL_L4_PROBE_S_CONFIG,
    "thermal-L4-probe-u": THERMAL_L4_PROBE_U_CONFIG,
}


def make_thermal_ladder_module(config_or_id: ThermalLevelConfig | str) -> ThermalLadderModule:
    if isinstance(config_or_id, ThermalLevelConfig):
        return ThermalLadderModule(config_or_id)
    if config_or_id in THERMAL_LADDER_CONFIGS:
        return ThermalLadderModule(THERMAL_LADDER_CONFIGS[config_or_id])
    raise KeyError(f"unknown thermal ladder config: {config_or_id!r}")
