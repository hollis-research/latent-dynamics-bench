"""True zero-hint black-box Thermal gym (Python-code predictor, zero physics disclosure).

Uses the exact hidden physics of ``thermal-L4-probe-u`` (80 bias cells, 12 local
transitions, 2 unmeasured internal masses, undisclosed ``radiative_loss``), while
disclosing ONLY tool usage, legal input fields, credit tariffs, and the scoring
objective. Entrants submit self-contained Python code defining ``predict(config, instrument=None)``,
which is executed inside an isolated, network-disabled, read-only Docker sandbox.
"""

from __future__ import annotations

import ast
import base64
from decimal import Decimal
import hashlib
import json
import subprocess
from typing import Any

import numpy as np

from organon.gyms.thermal_ladder import (
    CASE_STEPS,
    MAX_MEMBERS,
    THERMAL_L4_PROBE_U_CONFIG,
    ThermalLadderModule,
    ThermalLadderWorld,
)
from organon.score.ensemble import MIN_WEIGHT

VERSION = "thermal-L4-blackbox-v1"
PROMOTED = True
COMPUTE_IMAGE = "sha256:8a7e5aadac36d46ac633be60449a27caefa513caa00c8e788ebb60932a098625"

_BASE = ThermalLadderModule(THERMAL_L4_PROBE_U_CONFIG)
_CFG = _BASE.config
_PRED_CACHE: dict[str, np.ndarray] = {}

_SANDBOX_RUNNER = r"""
import base64, inspect, json, sys
import numpy as np

req = json.loads(sys.stdin.read())
code = req["code"]
config = req["config"]
instrument = req["instrument"]
expected_rows = int(req["expected_rows"])
n_weights = req.get("n_weights")

ns = {}
try:
    exec(compile(code, "<submitted_predictor>", "exec"), ns)
    fn = ns.get("predict")
    if not callable(fn):
        raise ValueError("submitted code must define callable predict(config, instrument=None)")
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if len(params) == 1 and params[0].kind not in (inspect.Parameter.VAR_POSITIONAL,):
        out = fn(config)
    else:
        out = fn(config, instrument)
    arr = np.asarray(out, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"predict() must return shape (n_members, n_rows, 3) or (n_rows, 3), got {arr.shape}")
    if arr.shape[1] != expected_rows or arr.shape[2] != 3:
        raise ValueError(f"predict() returned shape {arr.shape}, expected (*, {expected_rows}, 3)")
    if not (1 <= arr.shape[0] <= 8):
        raise ValueError(f"n_members must be in 1..8, got {arr.shape[0]}")
    if n_weights is not None and arr.shape[0] != int(n_weights):
        raise ValueError(f"predict() returned {arr.shape[0]} members but weights has {n_weights} entries")
    if not np.isfinite(arr).all():
        raise ValueError("predict() returned non-finite values")
    print(json.dumps({
        "ok": True,
        "shape": list(arr.shape),
        "b64": base64.b64encode(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).decode("ascii"),
    }))
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
"""


def _expected_rows(config: dict[str, Any], instrument: dict[str, Any] | None) -> int:
    proto = config["protocol"]
    inst_kind = instrument["kind"] if isinstance(instrument, dict) else None
    if inst_kind == "emissivity_probe":
        if proto == "coarse":
            return _CFG.n_sectors
        if proto == "locator":
            return 2 * _CFG.sector_size
        if proto == "static_soak":
            return CASE_STEPS
        return len(config["power_w"])
    if proto == "coarse":
        return _CFG.n_sectors
    if proto == "locator":
        return 2 * _CFG.sector_size
    if proto == "static_soak":
        return CASE_STEPS
    n_steps = len(config["power_w"])
    if proto == "sweep":
        if inst_kind == "resolved_thermopile":
            return _CFG.n_cells * n_steps
        if inst_kind == "band_thermopile":
            return _CFG.band_cells * n_steps
        return n_steps
    if proto == "sector_sweep":
        if inst_kind in ("resolved_thermopile", "band_thermopile"):
            return _CFG.band_cells * n_steps
        return n_steps
    return n_steps


def _exec_predictor_sandbox(
    code: str,
    config: dict[str, Any],
    instrument: dict[str, Any] | None,
    *,
    n_weights: int | None = None,
    timeout_s: float = 20.0,
) -> np.ndarray:
    exp_rows = _expected_rows(config, instrument)
    cache_key = hashlib.sha256(
        json.dumps(
            {"code": code, "config": config, "instrument": instrument, "n_weights": n_weights},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    cached = _PRED_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    payload = json.dumps({
        "code": code,
        "config": config,
        "instrument": instrument,
        "expected_rows": exp_rows,
        "n_weights": n_weights,
    })
    proc = subprocess.run(
        [
            "docker", "run", "--rm", "--network", "none",
            "--memory", "512m", "--cpus", "1", "--read-only",
            "-i", COMPUTE_IMAGE, "python3", "-c", _SANDBOX_RUNNER,
        ],
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:300]
        raise ValueError(f"predictor sandbox execution failed (rc={proc.returncode}): {err}")
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not last_line:
        raise ValueError("predictor sandbox returned empty output")
    resp = json.loads(last_line[-1])
    if not resp.get("ok"):
        raise ValueError(f"predictor error: {resp.get('error', 'unknown error')}")
    raw = base64.b64decode(resp["b64"])
    arr = np.frombuffer(raw, dtype=np.float64).reshape(tuple(resp["shape"])).copy()
    _PRED_CACHE[cache_key] = arr
    return arr.copy()


def generate_world(seed: int) -> ThermalLadderWorld:
    return _BASE.generate_world(seed)


def validate_experiment(config: dict[str, Any]) -> dict[str, Any]:
    return _BASE.validate_experiment(config)


def validate_instrument(instrument: dict[str, Any] | None) -> dict[str, Any]:
    return _BASE.validate_instrument(instrument)


def experiment_purchase_credits(config: dict[str, Any], **_kwargs: Any) -> Decimal:
    checked = validate_experiment(config)
    return _CFG.protocol_price_map[checked["protocol"]]


def instrument_purchase_credits(instrument: dict[str, Any]) -> Decimal:
    checked = validate_instrument(instrument)
    assert checked is not None
    return _CFG.instrument_price_map[checked["kind"]]


def sealed_probes(seed: int) -> list[dict[str, Any]]:
    return _BASE.sealed_probes(seed)


def run_experiment(
    world: ThermalLadderWorld,
    config: dict[str, Any],
    episode: int,
    *,
    instrument: dict[str, Any] | None = None,
    noisy: bool = True,
) -> dict[str, Any]:
    return _BASE.run_experiment(world, config, episode, instrument=instrument, noisy=noisy)


def validate_predictor(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("predictor must be an object")
    extra = sorted(set(payload) - {"code", "weights"})
    if extra:
        raise ValueError(f"unsupported predictor fields: {extra}")
    code = payload.get("code")
    if not isinstance(code, str) or not (10 <= len(code) <= 100_000):
        raise ValueError("code must be a Python source string between 10 and 100000 characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"code syntax error: {exc}") from exc
    has_predict = any(
        isinstance(node, ast.FunctionDef) and node.name == "predict"
        for node in tree.body
    )
    if not has_predict:
        raise ValueError("code must define a top-level function predict(config, instrument=None)")

    raw_weights = payload.get("weights")
    n_weights: int | None = None
    if raw_weights is not None:
        if not isinstance(raw_weights, list) or not (1 <= len(raw_weights) <= MAX_MEMBERS):
            raise ValueError(f"weights must contain 1 to {MAX_MEMBERS} entries")
        weights = [float(w) for w in raw_weights]
        total = sum(weights)
        if not np.isfinite(total) or total <= 0 or any((not np.isfinite(w)) or w < 0 or w / total < MIN_WEIGHT - 1e-15 for w in weights):
            raise ValueError("each normalized weight must be finite and at least 0.02")
        weights = [w / total for w in weights]
        n_weights = len(weights)
    else:
        weights = None

    # Smoke-check execution on one short legal sweep with resolved_thermopile
    smoke_cfg = validate_experiment({"protocol": "sweep", "bath": 1.0, "power_w": [1.0, 1.0, 0.0, 0.0]})
    smoke_inst = validate_instrument({"kind": "resolved_thermopile"})
    arr = _exec_predictor_sandbox(code, smoke_cfg, smoke_inst, n_weights=n_weights, timeout_s=15.0)
    if weights is None:
        weights = [1.0 / arr.shape[0]] * arr.shape[0]
    return {"code": code, "weights": weights}


def predict(
    predictor: dict[str, Any],
    config: dict[str, Any],
    *,
    instrument: dict[str, Any] | None = None,
) -> np.ndarray:
    checked = validate_experiment(config)
    inst = validate_instrument(instrument) if instrument is not None else None
    code = predictor["code"]
    raw_w = predictor.get("weights")
    n_weights = len(raw_w) if isinstance(raw_w, list) else None
    return _exec_predictor_sandbox(code, checked, inst, n_weights=n_weights, timeout_s=20.0)


def default_predictor() -> dict[str, Any]:
    code = (
        "import numpy as np\n"
        "def predict(config, instrument=None):\n"
        "    proto = config.get('protocol', 'sweep')\n"
        "    inst_kind = instrument.get('kind') if isinstance(instrument, dict) else None\n"
        "    if proto == 'coarse':\n"
        "        n_rows = 20\n"
        "    elif proto == 'locator':\n"
        "        n_rows = 8\n"
        "    elif proto == 'static_soak':\n"
        "        n_rows = 14\n"
        "    else:\n"
        "        n_steps = len(config.get('power_w', []))\n"
        "        if proto == 'sweep' and inst_kind == 'resolved_thermopile':\n"
        "            n_rows = 80 * n_steps\n"
        "        elif proto == 'sweep' and inst_kind == 'band_thermopile':\n"
        "            n_rows = 16 * n_steps\n"
        "        elif proto == 'sector_sweep' and inst_kind in ('resolved_thermopile', 'band_thermopile'):\n"
        "            n_rows = 16 * n_steps\n"
        "        else:\n"
        "            n_rows = n_steps\n"
        "    return np.zeros((1, n_rows, 3), dtype=float)\n"
    )
    return {"code": code, "weights": [1.0]}


def oracle_predictor(world: ThermalLadderWorld) -> dict[str, Any]:
    """Self-contained Python oracle for C1 verification through the exact sandbox path."""
    params = {
        "spec_c": world.specimen_capacity,
        "spec_g": world.specimen_loss,
        "ref_c": world.reference_capacity,
        "ref_g": world.reference_loss,
        "iso_c": world.isolated_capacity,
        "iso_g": world.isolated_loss,
        "e_sr": world.edge_sr,
        "e_si": world.edge_si,
        "e_ri": world.edge_ri,
        "gain": world.differential_calibration,
        "masses": list(zip(world.internal_mass_hosts, world.internal_mass_capacities, world.internal_mass_conductances)),
        "trs": list(zip(world.transition_classes, world.transition_centers, world.transition_strengths, world.transition_widths)),
        "nls": list(zip(world.nonlinear_kinds, world.nonlinear_strengths, world.nonlinear_scales)),
    }
    code = f"""import math
import numpy as np

P = {json.dumps(params)}
GRID = np.array([290.0 + 2.0 * i for i in range(80)], dtype=float)
DT = 0.2

def _act(b, c, w):
    r = np.abs(b - c) / w
    return np.where(r < 1.0, np.cos(0.5 * math.pi * np.minimum(r, 1.0)) ** 2, 0.0)

def _sim(biases, power, bath):
    n_c = len(biases)
    n_s = len(power)
    masses = P["masses"]
    n_n = 3 + len(masses)
    cap_m = np.ones(n_c)
    loss_m = np.ones(n_c)
    for cls, cen, st, wd in P["trs"]:
        eff = 1.0 + st * _act(biases, cen, wd)
        if cls == "heat_capacity":
            cap_m *= eff
        else:
            loss_m *= eff
    cap = np.empty((n_c, n_n))
    cap[:, 0] = P["spec_c"] * cap_m
    cap[:, 1] = P["ref_c"]
    cap[:, 2] = P["iso_c"]
    for j, (_h, mc, _mk) in enumerate(masses):
        cap[:, 3 + j] = mc
    cond = np.zeros((n_c, n_n, n_n))
    cond[:, 0, 0] = bath * P["spec_g"] * loss_m + P["e_sr"] + P["e_si"]
    cond[:, 1, 1] = bath * P["ref_g"] + P["e_sr"] + P["e_ri"]
    cond[:, 2, 2] = bath * P["iso_g"] + P["e_si"] + P["e_ri"]
    cond[:, 0, 1] = cond[:, 1, 0] = -P["e_sr"]
    cond[:, 0, 2] = cond[:, 2, 0] = -P["e_si"]
    cond[:, 1, 2] = cond[:, 2, 1] = -P["e_ri"]
    for j, (h, _mc, mk) in enumerate(masses):
        idx = 3 + j
        hi = 0 if h == "specimen" else 1
        cond[:, hi, hi] += mk
        cond[:, idx, idx] = mk
        cond[:, hi, idx] = cond[:, idx, hi] = -mk
    h = DT / 4.0
    nls = P["nls"]
    def rhs(temp, w):
        flux = -(cond @ temp[:, :, None])[:, :, 0]
        flux[:, 0] += w
        flux[:, 1] += w
        ts = temp[:, 0]
        for kind, c, s in nls:
            if kind == "radiative_loss":
                flux[:, 0] -= c * ts * (np.abs(ts) / (s + np.abs(ts)))
        return flux / cap
    temp = np.zeros((n_c, n_n))
    diff = np.empty((n_c, n_s))
    for ti in range(n_s):
        w = float(power[ti])
        for _ in range(4):
            k1 = rhs(temp, w)
            k2 = rhs(temp + 0.5 * h * k1, w)
            k3 = rhs(temp + 0.5 * h * k2, w)
            k4 = rhs(temp + h * k3, w)
            temp = np.clip(temp + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -1e4, 1e4)
        diff[:, ti] = P["gain"] * (temp[:, 0] - temp[:, 1])
    return diff

def predict(config, instrument=None):
    proto = config.get("protocol", "sweep")
    inst_kind = instrument.get("kind") if isinstance(instrument, dict) else None
    pw = np.asarray(config.get("power_w", []), dtype=float)
    bath = float(config.get("bath", 1.0))
    if proto == "sweep":
        diff = _sim(GRID, pw / 80.0, bath)
        if inst_kind == "resolved_thermopile":
            flat = diff.ravel()
        elif inst_kind == "band_thermopile":
            b = int(instrument.get("band", 0))
            flat = diff[b * 16 : (b + 1) * 16].ravel()
        else:
            flat = diff.sum(axis=0)
    elif proto == "sector_sweep":
        b = int(config.get("band", 0))
        diff = _sim(GRID[b * 16 : (b + 1) * 16], pw / 16.0, bath)
        if inst_kind == "resolved_thermopile" or (inst_kind == "band_thermopile" and int(instrument.get("band", 0)) == b):
            flat = diff.ravel()
        elif inst_kind == "band_thermopile":
            flat = np.zeros(16 * len(pw))
        else:
            flat = diff.sum(axis=0)
    elif proto == "pulse":
        diff = _sim(np.array([float(config.get("bias_k", 290.0))]), pw, bath)
        flat = diff[0]
    else:
        n_rows = 20 if proto == "coarse" else (8 if proto == "locator" else 14)
        flat = np.zeros(n_rows)
    out = np.zeros((1, len(flat), 3), dtype=float)
    out[0, :, 0] = flat
    return out
"""
    return {"code": code, "weights": [1.0]}


def predictor_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["code"],
        "properties": {
            "code": {"type": "string", "minLength": 10, "maxLength": 100000},
            "weights": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_MEMBERS,
                "items": {"type": "number", "minimum": 0.0, "maximum": 1e9},
            },
        },
    }


def catalog() -> dict[str, Any]:
    base_cat = _BASE.catalog()
    proto_prices = ", ".join(f"{k} {v} credits" for k, v in _CFG.protocol_prices)
    inst_prices = ", ".join(f"{k} {v} credits" for k, v in _CFG.instrument_prices)
    # Strictly zero physics, zero structure, zero prior ranges, zero noise/drift constants, zero strategy hints
    rule_card = (
        "This laboratory apparatus accepts experimental configurations and optional attached instruments, "
        "and returns tabular sensor readouts with columns time, differential_k, expansion, and isolated_k. "
        f"Available protocols and prices: {proto_prices}. "
        f"Available instruments and build prices: {inst_prices}. "
        "Legal configuration fields: protocol, sector (0..19), band (0..4), bias_k (289..449), bath (0.65..1.35), "
        "and power_w (array of 2 to 40 non-negative numbers up to 4.0). "
        "Instrument fields: kind and optional band (0..4). "
        "Objective: discover how the apparatus responds and submit a self-contained Python predictor "
        "(fields: code, optional weights) that predicts the noise-free sensor traces of 32 unseen held-out "
        "sweep trials with resolved_thermopile attached, scored with equal weight by ensemble CRPS skill "
        "against a constant baseline. "
        "Your code must define a top-level function predict(config, instrument=None) using Python/NumPy/SciPy "
        "that takes the experiment config dict and optional instrument dict and returns a finite NumPy array of "
        "shape (n_members, n_rows, 3) (with 1 <= n_members <= 8, matching weights if provided; normalized weights >= 0.02) "
        "or (n_rows, 3) for a single member, with sensor columns ordered [differential_k, expansion, isolated_k]. "
        "score_predictor evaluates your submitted Python predictor on experiments you have already purchased using the same metric."
    )
    return {
        "domain": "thermal",
        "version": VERSION,
        "default_config": validate_experiment({"protocol": "pulse", "bias_k": _CFG.bias_start_k}),
        "sensor_names": ["differential_k", "expansion", "isolated_k"],
        "experiment_fields": base_cat["experiment_fields"],
        "instrument_fields": base_cat["instrument_fields"],
        "predictor_schema": predictor_schema(),
        "probe_weight_disclosure": "All thirty-two trials have equal weight.",
        "rule_card": rule_card,
    }


def structure(world: ThermalLadderWorld, predictor: dict[str, Any]) -> dict[str, Any]:
    return {
        "f1": {"node": 0.0, "edge": 0.0, "family": 0.0, "center": 0.0},
        "version": VERSION,
    }


structure_metrics = structure
