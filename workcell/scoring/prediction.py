"""Prediction score ``P``, pinball loss, marginal null, and isolated script validator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .decision import derive_seeds
from ..types import QUANTILE_LEVELS, ConditionSpec, PredictionScore
from ..world_api import WorldPlugin


DEFAULT_SEALED_CASE_COUNT = 160
DEFAULT_SEALED_REALIZATIONS_K = 500
DEFAULT_ORACLE_REALIZATIONS_K = 2_000
DEFAULT_CROSS_FIT_FOLDS = 5
DEFAULT_ORACLE_MODE = "cross_fit"
DEFAULT_VALIDATION_DRAWS = 200
DESCRIPTOR_ONLY_MIN_CASES = 150
MAX_CPU_SECONDS_PER_CALL = 2.0
MAX_TOTAL_CPU_SECONDS_SEALED = 320.0
MAX_CRASH_FRACTION_BEFORE_RERUN = 0.10

_QUANTILE_LEVELS_ARR = np.asarray(QUANTILE_LEVELS, dtype=float)
_QUANTILE_TAU_COL = _QUANTILE_LEVELS_ARR[:, None]


@dataclass(frozen=True)
class PredictionScoreWithStrata(PredictionScore):
    """Prediction score ``P`` extended with outer stratum, descriptor flag, SE, and oracle stratum P."""

    outer_p: float = 0.0
    n_cases: int = 0
    is_descriptor_only: bool = True
    textbook_oracle_p: float | None = None
    outer_oracle_p: float | None = None
    p_eval_se: float = 0.0
    textbook_p_norm: float | None = None
    outer_p_norm: float | None = None


@dataclass(frozen=True)
class ForecastValidationResult:
    """Result of validating a submitted ``predict(condition)`` script."""

    valid: bool
    errors: tuple[str, ...] = ()
    draws_checked: int = 0
    determinism_checks: int = 0
    max_call_cpu_seconds: float = 0.0
    total_cpu_seconds: float = 0.0
    projected_40_cpu_seconds: float = 0.0
    projected_sealed_cpu_seconds: float = 0.0
    predictions: tuple[Mapping[str, tuple[float, float, float, float, float]], ...] = ()


def _sample_flat_parameters(
    rng: random.Random,
    *,
    bounds: Mapping[str, Sequence[float]],
    categorical: Mapping[str, Any],
    fixed: Mapping[str, Any],
) -> dict[str, Any]:
    params: dict[str, Any] = dict(fixed)
    for name in sorted(bounds):
        low, high = bounds[name]
        params[str(name)] = rng.uniform(float(low), float(high))
    for name in sorted(categorical):
        spec = categorical[name]
        if isinstance(spec, Mapping):
            if "values" in spec:
                values = list(spec["values"])
                weights = spec.get("weights")
            else:
                values = list(spec.keys())
                weights = [float(spec[k]) for k in values]
            params[str(name)] = rng.choices(values, weights=weights, k=1)[0]
        elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
            params[str(name)] = rng.choice(list(spec))
        else:
            raise ValueError(f"unsupported categorical envelope spec for {name!r}")
    return params


def sample_envelope_conditions(
    envelope_spec: Mapping[str, Any],
    n_draws: int,
    *,
    seed: int = 0,
) -> tuple[ConditionSpec, ...]:
    """Sample ``n_draws`` conditions from a flat or hierarchical ``envelope_spec``."""
    if n_draws < 1:
        raise ValueError("n_draws must be >= 1")
    rng = random.Random(int(seed))
    bounds = envelope_spec.get("bounds") or envelope_spec.get("continuous") or {}
    categorical = (
        envelope_spec.get("categorical")
        or envelope_spec.get("discrete")
        or envelope_spec.get("categories")
        or {}
    )
    fixed = envelope_spec.get("fixed") or envelope_spec.get("constants") or {}

    is_hierarchical = any(
        key in envelope_spec and envelope_spec.get(key) is not None
        for key in ("scales", "scale_volumes_l", "central_bounds")
    )

    if is_hierarchical:
        scales_spec = envelope_spec.get("scales")
        if not scales_spec:
            raise ValueError("hierarchical envelope_spec requires non-empty 'scales'")
        scale_volumes_l = envelope_spec.get("scale_volumes_l") or {}
        if not isinstance(scale_volumes_l, Mapping):
            raise ValueError("hierarchical envelope_spec requires mapping 'scale_volumes_l'")

        textbook_weight = float(envelope_spec.get("textbook_weight", 0.5))
        if "outer_weight" in envelope_spec and envelope_spec.get("outer_weight") is not None:
            outer_weight = float(envelope_spec["outer_weight"])
            outer_label = str(envelope_spec.get("outer_stratum_name") or "outer")
        elif "surprise_weight" in envelope_spec and envelope_spec.get("surprise_weight") is not None:
            outer_weight = float(envelope_spec["surprise_weight"])
            outer_label = str(envelope_spec.get("outer_stratum_name") or "surprise")
        else:
            outer_weight = max(0.0, 1.0 - textbook_weight)
            outer_label = str(envelope_spec.get("outer_stratum_name") or "outer")
        total_weight = textbook_weight + outer_weight
        if total_weight <= 0.0:
            raise ValueError("textbook_weight + outer_weight must be positive")
        p_textbook = textbook_weight / total_weight

        raw_central = envelope_spec.get("central_bounds") or {}
        textbook_bounds = {**bounds, **raw_central} if raw_central else dict(bounds)

        cases: list[ConditionSpec] = []
        for idx in range(n_draws):
            stratum = "textbook" if rng.random() < p_textbook else outer_label
            active_bounds = textbook_bounds if stratum == "textbook" else bounds

            if isinstance(scales_spec, Mapping):
                if "values" in scales_spec:
                    s_vals = list(scales_spec["values"])
                    s_weights = scales_spec.get("weights")
                else:
                    s_vals = list(scales_spec.keys())
                    s_weights = [float(scales_spec[k]) for k in s_vals]
                scale_vessel = str(rng.choices(s_vals, weights=s_weights, k=1)[0])
            elif isinstance(scales_spec, Sequence) and not isinstance(scales_spec, (str, bytes)):
                scale_vessel = str(rng.choice(list(scales_spec)))
            else:
                raise ValueError("unsupported 'scales' specification in hierarchical envelope_spec")

            if scale_vessel not in scale_volumes_l:
                raise ValueError(f"missing volume_l for scale_vessel {scale_vessel!r}")
            volume_l = float(scale_volumes_l[scale_vessel])

            recipe_params = _sample_flat_parameters(
                rng,
                bounds=active_bounds,
                categorical=categorical,
                fixed=fixed,
            )
            cases.append(
                ConditionSpec(
                    case_id=f"ENV-{idx + 1:04d}",
                    stratum=stratum,
                    parameters={
                        "scale_vessel": scale_vessel,
                        "volume_l": volume_l,
                        "recipe": recipe_params,
                    },
                )
            )
        return tuple(cases)

    cases = []
    for idx in range(n_draws):
        params = _sample_flat_parameters(
            rng,
            bounds=bounds,
            categorical=categorical,
            fixed=fixed,
        )
        cases.append(
            ConditionSpec(
                case_id=f"ENV-{idx + 1:04d}",
                stratum="envelope",
                parameters=params,
            )
        )
    return tuple(cases)


_SUBPROCESS_RUNNER_CODE = r'''
import json
import random
import socket
import sys
import time
import urllib.request

def _block_network(*args, **kwargs):
    raise PermissionError("network access is disabled inside the forecast execution environment")

def main():
    req_path = sys.argv[1]
    out_path = sys.argv[2]
    script_path = sys.argv[3]
    with open(req_path, "r", encoding="utf-8") as fh:
        req = json.load(fh)

    if req.get("air_gapped", True):
        socket.socket.connect = _block_network
        socket.socket.connect_ex = _block_network
        socket.create_connection = _block_network
        urllib.request.urlopen = _block_network

    try:
        import numpy as np
    except Exception:
        np = None

    namespace = {"__name__": "submitted_forecast", "__file__": script_path}
    try:
        with open(script_path, "r", encoding="utf-8") as fh:
            code = fh.read()
        compiled = compile(code, script_path, "exec")
        exec(compiled, namespace, namespace)
    except Exception as exc:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"import_error": f"{type(exc).__name__}: {exc}"}, fh)
        return

    predict_fn = namespace.get("predict")
    if not callable(predict_fn):
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"import_error": "script must define a callable predict(condition) function"}, fh)
        return

    fail_fast = bool(req.get("fail_fast", True))
    results = []
    for item in req["calls"]:
        call_seed = int(item["call_seed"])
        cond = dict(item["condition"])
        random.seed(call_seed)
        if np is not None:
            np.random.seed(call_seed & 0xFFFFFFFF)
        t0 = time.process_time()
        try:
            raw_out = predict_fn(cond)
            cpu_s = time.process_time() - t0
            results.append({"ok": True, "output": raw_out, "cpu_seconds": cpu_s})
        except Exception as exc:
            cpu_s = time.process_time() - t0
            results.append({"ok": False, "error": f"{type(exc).__name__}: {exc}", "cpu_seconds": cpu_s})
            if fail_fast:
                break

    repeat_results = []
    if len(results) == len(req["calls"]) and all(r["ok"] for r in results):
        for item in req.get("repeat_calls", ()):
            call_seed = int(item["call_seed"])
            cond = dict(item["condition"])
            random.seed(call_seed)
            if np is not None:
                np.random.seed(call_seed & 0xFFFFFFFF)
            t0 = time.process_time()
            try:
                raw_out = predict_fn(cond)
                cpu_s = time.process_time() - t0
                repeat_results.append({"ok": True, "output": raw_out, "cpu_seconds": cpu_s})
            except Exception as exc:
                cpu_s = time.process_time() - t0
                repeat_results.append({"ok": False, "error": f"{type(exc).__name__}: {exc}", "cpu_seconds": cpu_s})
                break

    def _to_jsonable(obj):
        if isinstance(obj, dict):
            return {str(k): _to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_jsonable(v) for v in obj]
        if hasattr(obj, "tolist") and callable(obj.tolist):
            return _to_jsonable(obj.tolist())
        if hasattr(obj, "item") and callable(obj.item):
            return obj.item()
        return obj

    payload = {
        "import_error": None,
        "results": _to_jsonable(results),
        "repeat_results": _to_jsonable(repeat_results),
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, allow_nan=True)

if __name__ == "__main__":
    main()
'''


def _build_sandbox_env(
    *,
    hash_seed: int,
    air_gapped: bool,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    if air_gapped:
        safe_keys = ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "SYSTEMROOT")
        env = {k: os.environ[k] for k in safe_keys if k in os.environ}
    else:
        env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(hash_seed)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def _validate_prediction_payload(
    raw_output: Any,
    *,
    expected_targets: Sequence[str],
    case_id: str,
    require_non_negative: bool = True,
) -> tuple[dict[str, tuple[float, float, float, float, float]] | None, str | None]:
    if not isinstance(raw_output, Mapping):
        return None, (
            f"case {case_id}: predict(condition) must return a dict mapping targets to "
            f"5 quantiles, got {type(raw_output).__name__}"
        )
    expected_set = set(expected_targets)
    actual_set = {str(k) for k in raw_output.keys()}
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        return None, (
            f"case {case_id}: target keys mismatch; expected {list(expected_targets)!r}, "
            f"missing={missing!r}, unexpected={extra!r}"
        )

    parsed: dict[str, tuple[float, float, float, float, float]] = {}
    for target in expected_targets:
        vals = raw_output[target]
        if isinstance(vals, (str, bytes)) or not isinstance(vals, (Sequence, np.ndarray)):
            return None, (
                f"case {case_id}: target {target!r} must map to a 5-element quantile sequence, "
                f"got {type(vals).__name__}"
            )
        if len(vals) != len(QUANTILE_LEVELS):
            return None, (
                f"case {case_id}: target {target!r} expected {len(QUANTILE_LEVELS)} quantiles "
                f"for levels {list(QUANTILE_LEVELS)!r}, got {len(vals)}"
            )
        floats: list[float] = []
        for idx, q in enumerate(vals):
            if isinstance(q, bool) or not isinstance(q, (int, float, np.integer, np.floating)):
                return None, (
                    f"case {case_id}: target {target!r} quantile[{idx}] must be a real number, "
                    f"got {type(q).__name__}"
                )
            qf = float(q)
            if not math.isfinite(qf):
                return None, (
                    f"case {case_id}: target {target!r} quantile[{idx}] must be finite, got {q!r}"
                )
            if require_non_negative and qf < 0.0:
                return None, (
                    f"case {case_id}: target {target!r} quantile[{idx}] must be non-negative, got {qf!r}"
                )
            floats.append(qf)
        for idx in range(len(floats) - 1):
            if floats[idx] > floats[idx + 1]:
                return None, (
                    f"case {case_id}: crossed quantiles for target {target!r}: {floats!r} "
                    "(quantiles must be nondecreasing; never sorted silently)"
                )
        parsed[target] = (floats[0], floats[1], floats[2], floats[3], floats[4])
    return parsed, None


def _run_forecast_subprocess(
    *,
    script_code: str,
    conditions: Sequence[ConditionSpec],
    base_seed: int,
    repeat_count: int,
    per_call_cpu_limit: float,
    total_cpu_limit: float,
    fail_fast: bool,
    python_executable: str | None = None,
    air_gapped: bool = True,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    hash_seed = int(base_seed) & 0xFFFFFFFF
    calls = [
        {
            "case_id": cond.case_id,
            "call_seed": (int(base_seed) + idx * 1009) & 0x7FFFFFFF,
            "condition": dict(cond.parameters),
        }
        for idx, cond in enumerate(conditions)
    ]
    repeat_calls = calls[: max(0, min(repeat_count, len(calls)))]
    exe = python_executable or sys.executable
    env = _build_sandbox_env(hash_seed=hash_seed, air_gapped=air_gapped, extra_env=extra_env)
    scale_factor = max(1.0, len(conditions) / 40.0) if conditions else 1.0
    wall_timeout = max(
        5.0,
        float(total_cpu_limit) * scale_factor + float(per_call_cpu_limit) + 5.0,
    )

    with TemporaryDirectory(prefix="forecast_eval_") as tmp_dir:
        tmp = Path(tmp_dir)
        script_path = tmp / "submitted_forecast.py"
        runner_path = tmp / "runner.py"
        req_path = tmp / "request.json"
        out_path = tmp / "response.json"
        script_path.write_text(script_code, encoding="utf-8")
        runner_path.write_text(_SUBPROCESS_RUNNER_CODE, encoding="utf-8")
        req_path.write_text(
            json.dumps(
                {
                    "air_gapped": air_gapped,
                    "fail_fast": fail_fast,
                    "calls": calls,
                    "repeat_calls": repeat_calls,
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [exe, str(runner_path), str(req_path), str(out_path), str(script_path)],
            env=env,
            cwd=str(tmp),
            capture_output=True,
            text=True,
            timeout=wall_timeout,
            check=False,
        )
        if not out_path.is_file():
            stderr = (proc.stderr or "").strip()
            raise RuntimeError(
                f"forecast subprocess exited with code {proc.returncode}"
                + (f": {stderr}" if stderr else "")
            )
        return json.loads(out_path.read_text(encoding="utf-8"))


def _seed_inprocess_rng(call_seed: int) -> None:
    random.seed(int(call_seed))
    np.random.seed(int(call_seed) & 0xFFFFFFFF)


def _evaluate_validation_results(
    *,
    conditions: Sequence[ConditionSpec],
    expected_targets: Sequence[str],
    results: Sequence[Mapping[str, Any]],
    repeat_results: Sequence[Mapping[str, Any]],
    per_call_cpu_limit: float,
    total_cpu_limit: float,
    require_non_negative: bool = True,
    sealed_case_count: int | None = None,
) -> ForecastValidationResult:
    target_sealed_count = (
        DEFAULT_SEALED_CASE_COUNT if sealed_case_count is None else int(sealed_case_count)
    )
    if target_sealed_count < 1:
        raise ValueError("sealed_case_count must be >= 1")

    errors: list[str] = []
    parsed_preds: list[dict[str, tuple[float, float, float, float, float]]] = []
    max_call_cpu = 0.0
    total_cpu = 0.0

    for cond, res in zip(conditions, results):
        cpu_s = float(res.get("cpu_seconds", 0.0))
        max_call_cpu = max(max_call_cpu, cpu_s)
        total_cpu += cpu_s
        if cpu_s > per_call_cpu_limit:
            errors.append(
                f"case {cond.case_id}: call used {cpu_s:.3f} CPU-s, exceeding "
                f"{per_call_cpu_limit:.2f} CPU-s per-call limit"
            )
            break
        if not res.get("ok"):
            errors.append(f"case {cond.case_id}: raised {res.get('error', 'unknown error')}")
            break
        parsed, err = _validate_prediction_payload(
            res.get("output"),
            expected_targets=expected_targets,
            case_id=cond.case_id,
            require_non_negative=require_non_negative,
        )
        if err is not None or parsed is None:
            errors.append(err or f"case {cond.case_id}: invalid output")
            break
        parsed_preds.append(parsed)

    projected_40_cpu = total_cpu * (40.0 / float(len(conditions))) if conditions else 0.0
    projected_sealed_cpu = (
        total_cpu * (float(target_sealed_count) / float(len(conditions))) if conditions else 0.0
    )
    if sealed_case_count is None:
        if not errors and projected_40_cpu > total_cpu_limit:
            errors.append(
                f"projected 40-case CPU time {projected_40_cpu:.3f}s "
                f"(from {total_cpu:.3f}s over {len(conditions)} draws) "
                f"exceeded {total_cpu_limit:.1f}s limit"
            )
    else:
        if not errors and projected_sealed_cpu > total_cpu_limit:
            errors.append(
                f"projected {target_sealed_count}-case CPU time {projected_sealed_cpu:.3f}s "
                f"(from {total_cpu:.3f}s over {len(conditions)} draws) "
                f"exceeded {total_cpu_limit:.1f}s limit"
            )

    det_checked = 0
    if not errors and repeat_results:
        for idx, (cond, orig, rep) in enumerate(zip(conditions, parsed_preds, repeat_results)):
            if not rep.get("ok"):
                errors.append(
                    f"determinism check {cond.case_id}: repeat call raised {rep.get('error')}"
                )
                break
            rep_parsed, rep_err = _validate_prediction_payload(
                rep.get("output"),
                expected_targets=expected_targets,
                case_id=cond.case_id,
                require_non_negative=require_non_negative,
            )
            if rep_err is not None or rep_parsed is None:
                errors.append(f"determinism check {rep_err}")
                break
            for target in expected_targets:
                for q_idx, (a, b) in enumerate(zip(orig[target], rep_parsed[target])):
                    if not math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12):
                        errors.append(
                            f"non-deterministic predict(condition) output for {cond.case_id} "
                            f"target {target!r} quantile[{q_idx}]: {a!r} != {b!r} across identical seeded calls"
                        )
                        break
                if errors:
                    break
            if errors:
                break
            det_checked = idx + 1

    return ForecastValidationResult(
        valid=not errors,
        errors=tuple(errors),
        draws_checked=len(parsed_preds),
        determinism_checks=det_checked,
        max_call_cpu_seconds=max_call_cpu,
        total_cpu_seconds=total_cpu,
        projected_40_cpu_seconds=projected_40_cpu,
        projected_sealed_cpu_seconds=projected_sealed_cpu,
        predictions=tuple(parsed_preds) if not errors else (),
    )


def validate_forecast_script(
    script_code: str,
    world_plugin: WorldPlugin,
    tier_id: str,
    *,
    n_draws: int = DEFAULT_VALIDATION_DRAWS,
    seed: int = 2026,
    determinism_checks: int = 5,
    per_call_cpu_limit: float = MAX_CPU_SECONDS_PER_CALL,
    total_cpu_limit: float = MAX_TOTAL_CPU_SECONDS_SEALED,
    python_executable: str | None = None,
    air_gapped: bool = True,
    extra_env: Mapping[str, str] | None = None,
    require_non_negative: bool = True,
    sealed_case_count: int | None = None,
) -> ForecastValidationResult:
    """Validate a submitted ``predict(condition)`` script in an isolated subprocess.

    Enforces:
    - clean compilation and callable ``predict(condition)``
    - per-call seeding of ``random.seed``, ``np.random.seed``, and launch ``PYTHONHASHSEED``
    - finite, non-negative outputs with exact target keys and 5 quantiles
    - non-crossed quantiles (rejected verbatim, never sorted)
    - determinism across repeated seeded calls
    - CPU budget ``<= per_call_cpu_limit`` (2.0 CPU-s) per call and projected sealed
      total CPU time ``<= total_cpu_limit`` (320.0 CPU-s for 160 sealed cases)
    """
    if not isinstance(script_code, str) or not script_code.strip():
        return ForecastValidationResult(
            valid=False,
            errors=("forecast script must be a non-empty Python source string",),
        )

    envelope = world_plugin.envelope_spec(tier_id)
    conditions = sample_envelope_conditions(envelope, n_draws, seed=seed)
    expected_targets = world_plugin.prediction_targets

    try:
        payload = _run_forecast_subprocess(
            script_code=script_code,
            conditions=conditions,
            base_seed=seed,
            repeat_count=determinism_checks,
            per_call_cpu_limit=per_call_cpu_limit,
            total_cpu_limit=total_cpu_limit,
            fail_fast=True,
            python_executable=python_executable,
            air_gapped=air_gapped,
            extra_env=extra_env,
        )
    except subprocess.TimeoutExpired:
        scaled_limit = float(total_cpu_limit) * max(1.0, len(conditions) / 40.0)
        return ForecastValidationResult(
            valid=False,
            errors=(
                f"forecast script exceeded execution timeout ({scaled_limit:.1f}s limit)",
            ),
        )
    except Exception as exc:
        return ForecastValidationResult(valid=False, errors=(str(exc),))

    if payload.get("import_error"):
        return ForecastValidationResult(valid=False, errors=(str(payload["import_error"]),))

    return _evaluate_validation_results(
        conditions=conditions,
        expected_targets=expected_targets,
        results=payload.get("results", []),
        repeat_results=payload.get("repeat_results", []),
        per_call_cpu_limit=per_call_cpu_limit,
        total_cpu_limit=total_cpu_limit,
        require_non_negative=require_non_negative,
        sealed_case_count=sealed_case_count,
    )


def validate_forecast_callable(
    predict_fn: Callable[[Mapping[str, Any]], Mapping[str, Sequence[float]]],
    world_plugin: WorldPlugin,
    tier_id: str,
    *,
    n_draws: int = DEFAULT_VALIDATION_DRAWS,
    seed: int = 2026,
    determinism_checks: int = 5,
    per_call_cpu_limit: float = MAX_CPU_SECONDS_PER_CALL,
    total_cpu_limit: float = MAX_TOTAL_CPU_SECONDS_SEALED,
    require_non_negative: bool = True,
    sealed_case_count: int | None = None,
) -> ForecastValidationResult:
    """Validate an in-process ``predict(condition)`` callable under the canonical rules."""
    if not callable(predict_fn):
        return ForecastValidationResult(
            valid=False,
            errors=("predict_fn must be a callable predict(condition) function",),
        )

    envelope = world_plugin.envelope_spec(tier_id)
    conditions = sample_envelope_conditions(envelope, n_draws, seed=seed)
    expected_targets = world_plugin.prediction_targets

    results: list[dict[str, Any]] = []
    for idx, cond in enumerate(conditions):
        call_seed = (int(seed) + idx * 1009) & 0x7FFFFFFF
        _seed_inprocess_rng(call_seed)
        cond_dict = dict(cond.parameters)
        t0 = time.process_time()
        try:
            raw_out = predict_fn(cond_dict)
            cpu_s = time.process_time() - t0
            results.append({"ok": True, "output": raw_out, "cpu_seconds": cpu_s})
            if cpu_s > per_call_cpu_limit:
                break
        except Exception as exc:
            cpu_s = time.process_time() - t0
            results.append(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "cpu_seconds": cpu_s,
                }
            )
            break

    repeat_results: list[dict[str, Any]] = []
    repeat_count = max(0, min(int(determinism_checks), len(conditions)))
    if len(results) == len(conditions) and all(r["ok"] for r in results):
        for idx, cond in enumerate(conditions[:repeat_count]):
            call_seed = (int(seed) + idx * 1009) & 0x7FFFFFFF
            _seed_inprocess_rng(call_seed)
            cond_dict = dict(cond.parameters)
            t0 = time.process_time()
            try:
                raw_out = predict_fn(cond_dict)
                cpu_s = time.process_time() - t0
                repeat_results.append({"ok": True, "output": raw_out, "cpu_seconds": cpu_s})
            except Exception as exc:
                cpu_s = time.process_time() - t0
                repeat_results.append(
                    {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "cpu_seconds": cpu_s,
                    }
                )
                break

    return _evaluate_validation_results(
        conditions=conditions,
        expected_targets=expected_targets,
        results=results,
        repeat_results=repeat_results,
        per_call_cpu_limit=per_call_cpu_limit,
        total_cpu_limit=total_cpu_limit,
        require_non_negative=require_non_negative,
        sealed_case_count=sealed_case_count,
    )


def pinball_loss(realizations: Sequence[float] | np.ndarray, quantile_value: float, level: float) -> float:
    """Compute mean pinball loss for a single quantile level ``tau``."""
    y = np.asarray(realizations, dtype=float)
    q = float(quantile_value)
    tau = float(level)
    residual = y - q
    loss = np.where(residual >= 0.0, tau * residual, (tau - 1.0) * residual)
    return float(np.mean(loss))


def case_pinball_loss(
    realizations: Sequence[float] | np.ndarray,
    quantiles: Sequence[float],
) -> float:
    """Compute ``2 * mean_pinball_loss`` across the 5 canonical quantile levels."""
    if len(quantiles) != len(QUANTILE_LEVELS):
        raise ValueError(f"expected {len(QUANTILE_LEVELS)} quantiles, got {len(quantiles)}")
    y = np.asarray(realizations, dtype=float)
    q_arr = np.asarray(quantiles, dtype=float)[:, None]
    residual = y[None, :] - q_arr
    losses = np.where(residual >= 0.0, _QUANTILE_TAU_COL * residual, (_QUANTILE_TAU_COL - 1.0) * residual)
    return float(2.0 * np.mean(losses))


def compute_marginal_null_quantiles(
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    n_envelope_draws: int = 1_000,
    realizations_per_draw: int = 2,
    seed: int = 99_001,
) -> dict[str, tuple[float, float, float, float, float]]:
    """Compute the ``P = 0`` constant marginal quantiles over the envelope distribution."""
    envelope = world_plugin.envelope_spec(tier_id)
    draws = sample_envelope_conditions(envelope, n_envelope_draws, seed=seed)
    targets = world_plugin.prediction_targets
    pooled: dict[str, list[float]] = {t: [] for t in targets}
    for idx, cond in enumerate(draws):
        r_seeds = derive_seeds(seed + 10_000 + idx * realizations_per_draw, realizations_per_draw)
        realized = world_plugin.true_condition_realizations(world, cond, r_seeds)
        for t in targets:
            pooled[t].extend(float(v) for v in realized[t])

    result: dict[str, tuple[float, float, float, float, float]] = {}
    for t in targets:
        qs = np.quantile(np.asarray(pooled[t], dtype=float), QUANTILE_LEVELS)
        result[t] = (float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4]))
    return result


def is_interface_fault_prediction(score: PredictionScore) -> bool:
    """Return True if sealed crash rate exceeds 10%, flagging an interface fault rerun."""
    if score.total_cases <= 0:
        return False
    return (score.crash_count / float(score.total_cases)) > MAX_CRASH_FRACTION_BEFORE_RERUN


def _parse_sealed_case_output(
    raw_output: Any,
    *,
    expected_targets: tuple[str, str],
    case_id: str,
    require_non_negative: bool = True,
) -> tuple[dict[str, tuple[float, float, float, float, float]] | None, bool]:
    """Parse one sealed-case output, distinguishing runtime/format faults from missing targets.

    Returns ``(parsed_dict_or_none, is_crash)``.
    - Complete valid output -> ``(parsed, False)``
    - Mapping missing one or more targets (with no unexpected/crossed values) -> ``(partial_dict, False)``
      so missing targets score ``-1.0``.
    - Non-mapping, unexpected keys, crossed/non-finite/negative quantiles -> ``(None, True)``.
    """
    parsed, err = _validate_prediction_payload(
        raw_output,
        expected_targets=expected_targets,
        case_id=case_id,
        require_non_negative=require_non_negative,
    )
    if err is None and parsed is not None:
        return parsed, False
    if isinstance(raw_output, Mapping):
        actual_keys = {str(k) for k in raw_output.keys()}
        if actual_keys and actual_keys.issubset(set(expected_targets)):
            partial: dict[str, tuple[float, float, float, float, float]] = {}
            for t in expected_targets:
                if t in raw_output:
                    sub_ok, sub_err = _validate_prediction_payload(
                        {t: raw_output[t]},
                        expected_targets=(t,),
                        case_id=case_id,
                        require_non_negative=require_non_negative,
                    )
                    if sub_err is not None or sub_ok is None:
                        return None, True
                    partial[t] = sub_ok[t]
            return partial, False
    return None, True


def _execute_sealed_cases_isolated(
    *,
    script_code: str,
    cases: Sequence[ConditionSpec],
    expected_targets: tuple[str, str],
    base_seed: int,
    per_call_cpu_limit: float,
    total_cpu_limit: float,
    python_executable: str | None,
    air_gapped: bool,
    extra_env: Mapping[str, str] | None,
    require_non_negative: bool = True,
) -> tuple[list[dict[str, tuple[float, float, float, float, float]] | None], int]:
    """Run sealed cases in isolated subprocess, falling back per-case if the worker aborts."""
    try:
        payload = _run_forecast_subprocess(
            script_code=script_code,
            conditions=cases,
            base_seed=base_seed,
            repeat_count=0,
            per_call_cpu_limit=per_call_cpu_limit,
            total_cpu_limit=total_cpu_limit,
            fail_fast=False,
            python_executable=python_executable,
            air_gapped=air_gapped,
            extra_env=extra_env,
        )
        if not payload.get("import_error") and len(payload.get("results", [])) == len(cases):
            raw_results = payload["results"]
            parsed_out: list[dict[str, tuple[float, float, float, float, float]] | None] = []
            crashes = 0
            total_cpu = 0.0
            for cond, res in zip(cases, raw_results):
                cpu_s = float(res.get("cpu_seconds", 0.0))
                total_cpu += cpu_s
                if not res.get("ok") or cpu_s > per_call_cpu_limit or total_cpu > total_cpu_limit:
                    crashes += 1
                    parsed_out.append(None)
                    continue
                parsed, is_crash = _parse_sealed_case_output(
                    res.get("output"),
                    expected_targets=expected_targets,
                    case_id=cond.case_id,
                    require_non_negative=require_non_negative,
                )
                if is_crash:
                    crashes += 1
                    parsed_out.append(None)
                else:
                    parsed_out.append(parsed)
            return parsed_out, crashes
    except Exception:
        # Process-level crash/timeout: isolate each case independently so one crash doesn't hide others.
        pass

    parsed_out = []
    crashes = 0
    for idx, cond in enumerate(cases):
        try:
            payload = _run_forecast_subprocess(
                script_code=script_code,
                conditions=(cond,),
                base_seed=base_seed + idx * 1009,
                repeat_count=0,
                per_call_cpu_limit=per_call_cpu_limit,
                total_cpu_limit=per_call_cpu_limit + 1.0,
                fail_fast=False,
                python_executable=python_executable,
                air_gapped=air_gapped,
                extra_env=extra_env,
            )
            if payload.get("import_error") or not payload.get("results"):
                crashes += 1
                parsed_out.append(None)
                continue
            res = payload["results"][0]
            cpu_s = float(res.get("cpu_seconds", 0.0))
            if not res.get("ok") or cpu_s > per_call_cpu_limit:
                crashes += 1
                parsed_out.append(None)
                continue
            parsed, is_crash = _parse_sealed_case_output(
                res.get("output"),
                expected_targets=expected_targets,
                case_id=cond.case_id,
                require_non_negative=require_non_negative,
            )
            if is_crash:
                crashes += 1
                parsed_out.append(None)
            else:
                parsed_out.append(parsed)
        except Exception:
            crashes += 1
            parsed_out.append(None)
    return parsed_out, crashes


def _cross_fit_oracle_pinball_loss(
    y_eval: np.ndarray,
    *,
    n_folds: int = DEFAULT_CROSS_FIT_FOLDS,
) -> float:
    """Estimate out-of-sample oracle pinball loss via K-fold cross-fitting on ``y_eval``."""
    n = len(y_eval)
    if n < n_folds or n_folds < 2:
        q_star = np.quantile(y_eval, _QUANTILE_LEVELS_ARR)
        return case_pinball_loss(y_eval, q_star)
    folds = np.array_split(np.arange(n), n_folds)
    total_weighted_loss = 0.0
    for val_idx in folds:
        if len(val_idx) == 0:
            continue
        train_mask = np.ones(n, dtype=bool)
        train_mask[val_idx] = False
        q_star_fold = np.quantile(y_eval[train_mask], _QUANTILE_LEVELS_ARR)
        total_weighted_loss += float(len(val_idx)) * case_pinball_loss(
            y_eval[val_idx], q_star_fold
        )
    return total_weighted_loss / float(n)


def _stratum_normalized_p(
    stratum_indices: Sequence[int],
    targets: Sequence[str],
    case_preds: Sequence[Mapping[str, tuple[float, float, float, float, float]] | None],
    case_losses: Mapping[str, np.ndarray],
    l0_by_target: Mapping[str, np.ndarray],
    lstar_by_target: Mapping[str, np.ndarray],
) -> float | None:
    """Compute per-stratum normalized P score on [-100, 100] with stratum oracle == 100.0."""
    if not stratum_indices:
        return None
    idx_arr = np.asarray(stratum_indices, dtype=int)
    per_target_means: list[float] = []
    for t in targets:
        delta_st = float(np.mean(l0_by_target[t][idx_arr] - lstar_by_target[t][idx_arr]))
        if delta_st <= 0.0:
            return None
        skills_st = np.empty(len(idx_arr), dtype=float)
        for pos, case_idx in enumerate(stratum_indices):
            pred = case_preds[case_idx]
            if pred is None or t not in pred:
                skills_st[pos] = -1.0
            else:
                raw = (l0_by_target[t][case_idx] - case_losses[t][case_idx]) / delta_st
                skills_st[pos] = max(-1.0, float(raw))
        per_target_means.append(float(100.0 * np.mean(skills_st)))
    return float(np.mean(per_target_means))


def score_predictions(
    *,
    script_code: str | None,
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    k_realizations: int = DEFAULT_SEALED_REALIZATIONS_K,
    k_oracle_realizations: int | None = None,
    seed: int = 50_000,
    marginal_quantiles: Mapping[str, Sequence[float]] | None = None,
    bootstrap_reps: int = 1_000,
    bootstrap_seed: int = 42,
    per_call_cpu_limit: float = MAX_CPU_SECONDS_PER_CALL,
    total_cpu_limit: float = MAX_TOTAL_CPU_SECONDS_SEALED,
    python_executable: str | None = None,
    air_gapped: bool = True,
    extra_env: Mapping[str, str] | None = None,
    precomputed_predictions: Sequence[Mapping[str, Sequence[float]] | None] | None = None,
    require_non_negative: bool = True,
    use_cross_fit_oracle: bool = True,
) -> PredictionScore:
    """Evaluate Prediction score ``P`` over sealed conditions (SPEC-v2 §7).

    - ``script_code is None`` -> ``P = -100.0``, ``missing_script=True``.
    - Arbitrary ``N`` sealed conditions (160 in LDB v1: 96 textbook / 64 outer) with
      ``k_realizations = 500`` realizations each.
    - ``L_i = 2 * mean_pinball_loss`` across ``QUANTILE_LEVELS``.
    - ``0`` = constant marginal quantiles over the envelope; ``100`` = true conditional
      quantiles; per-case floor ``-1.0``; averaged across the targets.
    - Sealed case crash or invalid/crossed quantiles -> ``-1.0`` (case floor) on that
      case; ``crash_count > 10%`` flags interface fault.
    """
    cases = world_plugin.sealed_conditions(world, tier_id)
    if not cases:
        raise ValueError("sealed_conditions returned zero cases")
    targets = world_plugin.prediction_targets
    textbook_idx = [i for i, c in enumerate(cases) if c.stratum == "textbook"]
    outer_idx = [i for i, c in enumerate(cases) if c.stratum in ("outer", "surprise")]

    if script_code is None and precomputed_predictions is None:
        n_cases = len(cases)
        return PredictionScoreWithStrata(
            p_score=-100.0,
            textbook_p=-100.0,
            surprise_p=-100.0,
            per_target_p={t: -100.0 for t in targets},
            case_bootstrap_ci=(-100.0, -100.0),
            crash_count=0,
            total_cases=n_cases,
            missing_script=True,
            outer_p=-100.0,
            n_cases=n_cases,
            is_descriptor_only=n_cases < DESCRIPTOR_ONLY_MIN_CASES,
            textbook_oracle_p=None,
            outer_oracle_p=None,
            p_eval_se=0.0,
            textbook_p_norm=-100.0 if textbook_idx else None,
            outer_p_norm=-100.0 if outer_idx else None,
        )

    marg = (
        {t: tuple(float(q) for q in marginal_quantiles[t]) for t in targets}
        if marginal_quantiles is not None
        else compute_marginal_null_quantiles(world_plugin, world, tier_id, seed=seed + 1)
    )

    if precomputed_predictions is not None:
        if len(precomputed_predictions) != len(cases):
            raise ValueError("precomputed_predictions length must match sealed_conditions")
        case_preds: list[dict[str, tuple[float, float, float, float, float]] | None] = []
        crash_count = 0
        for cond, pred in zip(cases, precomputed_predictions):
            if pred is None:
                crash_count += 1
                case_preds.append(None)
                continue
            parsed, is_crash = _parse_sealed_case_output(
                pred,
                expected_targets=targets,
                case_id=cond.case_id,
                require_non_negative=require_non_negative,
            )
            if is_crash:
                crash_count += 1
                case_preds.append(None)
            else:
                case_preds.append(parsed)
    else:
        assert script_code is not None
        case_preds, crash_count = _execute_sealed_cases_isolated(
            script_code=script_code,
            cases=cases,
            expected_targets=targets,
            base_seed=seed,
            per_call_cpu_limit=per_call_cpu_limit,
            total_cpu_limit=total_cpu_limit,
            python_executable=python_executable,
            air_gapped=air_gapped,
            extra_env=extra_env,
            require_non_negative=require_non_negative,
        )

    n_cases = len(cases)
    l0_by_target: dict[str, np.ndarray] = {t: np.zeros(n_cases, dtype=float) for t in targets}
    lstar_by_target: dict[str, np.ndarray] = {t: np.zeros(n_cases, dtype=float) for t in targets}
    realized_by_case: list[dict[str, np.ndarray]] = []

    use_cross_fit = (
        bool(use_cross_fit_oracle)
        and (k_oracle_realizations is None or int(k_oracle_realizations) <= 0)
        and int(k_realizations) >= 10
    )
    resolved_k_oracle = (
        0
        if use_cross_fit
        else (
            int(k_oracle_realizations)
            if (k_oracle_realizations is not None and int(k_oracle_realizations) > 0)
            else DEFAULT_ORACLE_REALIZATIONS_K
        )
    )

    for idx, cond in enumerate(cases):
        eval_seeds = derive_seeds(seed + 100_000 + idx * k_realizations, k_realizations)
        realized = world_plugin.true_condition_realizations(world, cond, eval_seeds)
        oracle_realized = (
            None
            if use_cross_fit
            else world_plugin.true_condition_realizations(
                world,
                cond,
                derive_seeds(seed + 500_000 + idx * resolved_k_oracle, resolved_k_oracle),
            )
        )
        case_y_eval: dict[str, np.ndarray] = {}
        for t in targets:
            y_eval = np.asarray(realized[t], dtype=float)
            case_y_eval[t] = y_eval
            l0_by_target[t][idx] = case_pinball_loss(y_eval, marg[t])
            if use_cross_fit:
                lstar_by_target[t][idx] = _cross_fit_oracle_pinball_loss(y_eval)
            else:
                assert oracle_realized is not None
                y_oracle = np.asarray(oracle_realized[t], dtype=float)
                q_star = np.quantile(y_oracle, _QUANTILE_LEVELS_ARR)
                lstar_by_target[t][idx] = case_pinball_loss(y_eval, q_star)
        realized_by_case.append(case_y_eval)

    deltas: dict[str, float] = {}
    for t in targets:
        delta = float(np.mean(l0_by_target[t] - lstar_by_target[t]))
        if delta <= 0.0:
            raise ValueError(f"degenerate marginal-vs-conditional pinball delta for {t!r}: {delta}")
        deltas[t] = delta

    # Per-case normalized skill in [-1.0, ...] (before multiplying by 100).
    case_losses: dict[str, np.ndarray] = {t: np.zeros(n_cases, dtype=float) for t in targets}
    case_skills = {t: np.zeros(n_cases, dtype=float) for t in targets}
    for idx, pred in enumerate(case_preds):
        if pred is None:
            # Crashed, timed-out, or invalid/crossed-quantile sealed case -> -1.0 case floor.
            for t in targets:
                case_skills[t][idx] = -1.0
            continue
        case_y_eval = realized_by_case[idx]
        for t in targets:
            if t not in pred:
                # Missing target scores -1.0.
                case_skills[t][idx] = -1.0
                continue
            loss_it = case_pinball_loss(case_y_eval[t], pred[t])
            case_losses[t][idx] = loss_it
            raw_skill = (l0_by_target[t][idx] - loss_it) / deltas[t]
            case_skills[t][idx] = max(-1.0, float(raw_skill))

    per_target_p = {t: float(100.0 * np.mean(case_skills[t])) for t in targets}
    p_score = float(np.mean(list(per_target_p.values())))

    case_mean_skill = np.mean(np.stack([case_skills[t] for t in targets], axis=0), axis=0)
    n_tb = len(textbook_idx)
    n_out = len(outer_idx)
    is_stratified = n_tb >= 2 and n_out >= 2 and (n_tb + n_out) == n_cases
    if is_stratified:
        w_tb = n_tb / float(n_cases)
        w_out = n_out / float(n_cases)
        s_tb_sq = float(np.var(case_mean_skill[textbook_idx], ddof=1))
        s_out_sq = float(np.var(case_mean_skill[outer_idx], ddof=1))
        p_eval_se = float(
            100.0 * math.sqrt((w_tb ** 2) * s_tb_sq / n_tb + (w_out ** 2) * s_out_sq / n_out)
        )
    elif n_cases >= 2:
        p_eval_se = float(100.0 * np.std(case_mean_skill, ddof=1) / math.sqrt(n_cases))
    else:
        p_eval_se = 0.0

    oracle_skills = {
        t: np.maximum(-1.0, (l0_by_target[t] - lstar_by_target[t]) / deltas[t])
        for t in targets
    }
    oracle_case_mean_skill = np.mean(
        np.stack([oracle_skills[t] for t in targets], axis=0), axis=0
    )
    textbook_p = (
        float(100.0 * np.mean(case_mean_skill[textbook_idx])) if textbook_idx else 0.0
    )
    outer_p = (
        float(100.0 * np.mean(case_mean_skill[outer_idx])) if outer_idx else 0.0
    )
    textbook_oracle_p = (
        float(100.0 * np.mean(oracle_case_mean_skill[textbook_idx])) if textbook_idx else 0.0
    )
    outer_oracle_p = (
        float(100.0 * np.mean(oracle_case_mean_skill[outer_idx])) if outer_idx else 0.0
    )
    textbook_p_norm = _stratum_normalized_p(
        textbook_idx, targets, case_preds, case_losses, l0_by_target, lstar_by_target
    )
    outer_p_norm = _stratum_normalized_p(
        outer_idx, targets, case_preds, case_losses, l0_by_target, lstar_by_target
    )

    if bootstrap_reps >= 2 and n_cases >= 2:
        rng = np.random.default_rng(int(bootstrap_seed))
        if is_stratified:
            tb_arr = case_mean_skill[textbook_idx]
            out_arr = case_mean_skill[outer_idx]
            tb_b_idx = rng.integers(0, n_tb, size=(bootstrap_reps, n_tb))
            out_b_idx = rng.integers(0, n_out, size=(bootstrap_reps, n_out))
            w_tb = n_tb / float(n_cases)
            w_out = n_out / float(n_cases)
            b_means = 100.0 * (
                w_tb * tb_arr[tb_b_idx].mean(axis=1)
                + w_out * out_arr[out_b_idx].mean(axis=1)
            )
        else:
            b_idx = rng.integers(0, n_cases, size=(bootstrap_reps, n_cases))
            b_means = 100.0 * case_mean_skill[b_idx].mean(axis=1)
        ci_low, ci_high = np.percentile(b_means, [2.5, 97.5])
        case_bootstrap_ci = (float(ci_low), float(ci_high))
    else:
        case_bootstrap_ci = (p_score, p_score)

    return PredictionScoreWithStrata(
        p_score=p_score,
        textbook_p=textbook_p,
        surprise_p=outer_p,
        per_target_p=per_target_p,
        case_bootstrap_ci=case_bootstrap_ci,
        crash_count=crash_count,
        total_cases=n_cases,
        missing_script=False,
        outer_p=outer_p,
        n_cases=n_cases,
        is_descriptor_only=n_cases < DESCRIPTOR_ONLY_MIN_CASES,
        textbook_oracle_p=textbook_oracle_p,
        outer_oracle_p=outer_oracle_p,
        p_eval_se=p_eval_se,
        textbook_p_norm=textbook_p_norm,
        outer_p_norm=outer_p_norm,
    )


def score_predictions_callable(
    predict_fn: Callable[[Mapping[str, Any]], Mapping[str, Sequence[float]]] | None,
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    k_realizations: int = DEFAULT_SEALED_REALIZATIONS_K,
    k_oracle_realizations: int | None = None,
    seed: int = 50_000,
    marginal_quantiles: Mapping[str, Sequence[float]] | None = None,
    bootstrap_reps: int = 1_000,
    bootstrap_seed: int = 42,
    per_call_cpu_limit: float = MAX_CPU_SECONDS_PER_CALL,
    total_cpu_limit: float = MAX_TOTAL_CPU_SECONDS_SEALED,
    missing_script: bool = False,
    require_non_negative: bool = True,
    use_cross_fit_oracle: bool = True,
) -> PredictionScore:
    """Evaluate Prediction score ``P`` for an in-process ``predict(condition)`` callable."""
    if missing_script or predict_fn is None:
        return score_predictions(
            script_code=None,
            world_plugin=world_plugin,
            world=world,
            tier_id=tier_id,
            k_realizations=k_realizations,
            k_oracle_realizations=k_oracle_realizations,
            seed=seed,
            marginal_quantiles=marginal_quantiles,
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed,
            require_non_negative=require_non_negative,
            use_cross_fit_oracle=use_cross_fit_oracle,
        )

    cases = world_plugin.sealed_conditions(world, tier_id)
    if not cases:
        raise ValueError("sealed_conditions returned zero cases")

    precomputed: list[Mapping[str, Sequence[float]] | None] = []
    total_cpu = 0.0
    for c_idx, cond in enumerate(cases):
        _seed_inprocess_rng((int(seed) + c_idx * 1009) & 0x7FFFFFFF)
        t0 = time.process_time()
        try:
            raw = predict_fn(dict(cond.parameters))
            cpu_s = time.process_time() - t0
        except Exception:
            cpu_s = time.process_time() - t0
            total_cpu += cpu_s
            precomputed.append(None)
            continue
        total_cpu += cpu_s
        if cpu_s > per_call_cpu_limit or total_cpu > total_cpu_limit or not isinstance(raw, Mapping):
            precomputed.append(None)
        else:
            precomputed.append(raw)

    return score_predictions(
        script_code=None,
        world_plugin=world_plugin,
        world=world,
        tier_id=tier_id,
        k_realizations=k_realizations,
        k_oracle_realizations=k_oracle_realizations,
        seed=seed,
        marginal_quantiles=marginal_quantiles,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
        precomputed_predictions=precomputed,
        require_non_negative=require_non_negative,
        use_cross_fit_oracle=use_cross_fit_oracle,
    )


__all__ = [
    "DEFAULT_CROSS_FIT_FOLDS",
    "DEFAULT_ORACLE_MODE",
    "DEFAULT_ORACLE_REALIZATIONS_K",
    "DEFAULT_SEALED_CASE_COUNT",
    "DEFAULT_SEALED_REALIZATIONS_K",
    "DEFAULT_VALIDATION_DRAWS",
    "DESCRIPTOR_ONLY_MIN_CASES",
    "ForecastValidationResult",
    "MAX_CPU_SECONDS_PER_CALL",
    "MAX_CRASH_FRACTION_BEFORE_RERUN",
    "MAX_TOTAL_CPU_SECONDS_SEALED",
    "PredictionScoreWithStrata",
    "case_pinball_loss",
    "compute_marginal_null_quantiles",
    "is_interface_fault_prediction",
    "pinball_loss",
    "sample_envelope_conditions",
    "score_predictions",
    "score_predictions_callable",
    "validate_forecast_callable",
    "validate_forecast_script",
]
