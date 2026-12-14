"""Hardened LDB-v3.0 multi-horizon prediction subprocess runner and scorer.

Lives outside ``_SCORING_CORE_FILES`` so frozen ``LDB-v2.0`` ``world_physics_sha256``
hashes remain byte-identical while ``LDB-v3.0`` predictors execute under hardened
batch isolation (``req_path`` unlinked and ``sys.argv`` stripped before ``exec()``).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

import numpy as np

from ..types import QUANTILE_LEVELS, ConditionSpec, PredictionScore
from ..world_api import WorldPlugin
from .decision import derive_seeds
from .prediction import (
    DEFAULT_SEALED_REALIZATIONS_K,
    DEFAULT_VALIDATION_DRAWS,
    MAX_CPU_SECONDS_PER_CALL,
    MAX_TOTAL_CPU_SECONDS_SEALED,
    ForecastValidationResult,
    _build_sandbox_env,
    _evaluate_validation_results,
    _validate_prediction_payload,
    compute_marginal_null_quantiles,
    sample_envelope_conditions,
    score_predictions as _core_score_predictions,
)


_HARDENED_SUBPROCESS_RUNNER_CODE = r'''
import json
import os
import random
import socket
import sys
import time
import urllib.request


def _block_network(*args, **kwargs):
    raise PermissionError("network access is disabled inside the forecast execution environment")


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


def _exec_predictor(script_path):
    namespace = {"__name__": "submitted_forecast", "__file__": script_path}
    with open(script_path, "r", encoding="utf-8") as fh:
        code = fh.read()
    compiled = compile(code, script_path, "exec")
    exec(compiled, namespace, namespace)
    return namespace


def _run_batch(predict_fn, items, *, fail_fast, np_mod):
    out = []
    for item in items:
        call_seed = int(item["call_seed"])
        cond = dict(item["condition"])
        random.seed(call_seed)
        if np_mod is not None:
            np_mod.random.seed(call_seed & 0xFFFFFFFF)
        t0 = time.process_time()
        try:
            raw_out = predict_fn(cond)
            cpu_s = time.process_time() - t0
            out.append({"ok": True, "output": raw_out, "cpu_seconds": cpu_s})
        except Exception as exc:
            cpu_s = time.process_time() - t0
            out.append({"ok": False, "error": f"{type(exc).__name__}: {exc}", "cpu_seconds": cpu_s})
            if fail_fast:
                break
    return out


def main():
    runner_path = sys.argv[0]
    req_path = sys.argv[1]
    out_path = sys.argv[2]
    script_path = sys.argv[3]

    with open(req_path, "r", encoding="utf-8") as fh:
        req = json.load(fh)

    # Immediately unlink the request payload and strip sys.argv before exec()
    # so adversarial predict() or module-level code cannot inspect batched conditions.
    os.unlink(req_path)
    try:
        os.unlink(runner_path)
    except OSError:
        pass
    sys.argv[:] = [script_path]

    air_gapped = bool(req.get("air_gapped", True))
    fail_fast = bool(req.get("fail_fast", True))
    calls = list(req["calls"])
    repeat_calls = list(req.get("repeat_calls", ()))
    del req, req_path, runner_path

    if air_gapped:
        socket.socket.connect = _block_network
        socket.socket.connect_ex = _block_network
        socket.create_connection = _block_network
        urllib.request.urlopen = _block_network

    try:
        import numpy as np
    except Exception:
        np = None

    try:
        namespace = _exec_predictor(script_path)
    except Exception as exc:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"import_error": f"{type(exc).__name__}: {exc}"}, fh)
        return

    predict_fn = namespace.get("predict")
    if not callable(predict_fn):
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"import_error": "script must define a callable predict(condition) function"}, fh)
        return

    results = _run_batch(predict_fn, calls, fail_fast=fail_fast, np_mod=np)

    repeat_results = []
    if len(results) == len(calls) and all(r["ok"] for r in results) and repeat_calls:
        repeat_results = _run_batch(predict_fn, repeat_calls, fail_fast=True, np_mod=np)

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


def resolve_target_non_negative_map(
    world_plugin: WorldPlugin,
    tier_id: str,
    targets: Sequence[str],
    *,
    default_non_negative: bool = True,
) -> dict[str, bool]:
    """Resolve per-target ``non_negative`` constraints from ``world_plugin.target_specs``."""
    non_neg: dict[str, bool] = {str(t): bool(default_non_negative) for t in targets}
    specs_fn = getattr(world_plugin, "target_specs", None)
    if not callable(specs_fn):
        return non_neg
    try:
        specs = specs_fn(tier_id)
    except TypeError:
        specs = specs_fn()
    for spec in specs or ():
        if isinstance(spec, Mapping):
            name = str(spec.get("name", ""))
            flag = bool(spec.get("non_negative", default_non_negative))
        else:
            name = str(getattr(spec, "name", ""))
            flag = bool(getattr(spec, "non_negative", default_non_negative))
        if name in non_neg:
            non_neg[name] = flag
    return non_neg


def _validate_mapping_per_target(
    raw_output: Any,
    *,
    expected_targets: Sequence[str],
    case_id: str,
    non_negative_by_target: Mapping[str, bool],
) -> tuple[dict[str, tuple[float, float, float, float, float]] | None, str | None]:
    """Validate all targets of a prediction mapping with per-target ``non_negative`` flags."""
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
        sub_ok, sub_err = _validate_prediction_payload(
            {target: raw_output[target]},
            expected_targets=(target,),
            case_id=case_id,
            require_non_negative=bool(non_negative_by_target.get(target, True)),
        )
        if sub_err is not None or sub_ok is None:
            return None, sub_err
        parsed[target] = sub_ok[target]
    return parsed, None


def _parse_sealed_case_output_v3(
    raw_output: Any,
    *,
    expected_targets: Sequence[str],
    case_id: str,
    non_negative_by_target: Mapping[str, bool],
) -> tuple[dict[str, tuple[float, float, float, float, float]] | None, bool]:
    """Parse one sealed-case output with per-target non-negativity (partial dicts allowed)."""
    parsed, err = _validate_mapping_per_target(
        raw_output,
        expected_targets=expected_targets,
        case_id=case_id,
        non_negative_by_target=non_negative_by_target,
    )
    if err is None and parsed is not None:
        return parsed, False
    if isinstance(raw_output, Mapping):
        actual_keys = {str(k) for k in raw_output.keys()}
        if actual_keys and actual_keys.issubset(set(expected_targets)):
            partial: dict[str, tuple[float, float, float, float, float]] = {}
            for target in expected_targets:
                if target in raw_output:
                    sub_ok, sub_err = _validate_prediction_payload(
                        {target: raw_output[target]},
                        expected_targets=(target,),
                        case_id=case_id,
                        require_non_negative=bool(non_negative_by_target.get(target, True)),
                    )
                    if sub_err is not None or sub_ok is None:
                        return None, True
                    partial[target] = sub_ok[target]
            return partial, False
    return None, True


def run_hardened_forecast_subprocess(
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
    """Execute ``script_code`` in an isolated subprocess with ``req_path`` unlinked and ``sys.argv`` stripped."""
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

    with TemporaryDirectory(prefix="forecast_eval_v3_") as tmp_dir:
        tmp = Path(tmp_dir)
        script_path = tmp / "submitted_forecast.py"
        runner_path = tmp / "runner.py"
        req_path = tmp / "request.json"
        out_path = tmp / "response.json"
        script_path.write_text(script_code, encoding="utf-8")
        runner_path.write_text(_HARDENED_SUBPROCESS_RUNNER_CODE, encoding="utf-8")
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
    """Drop-in hardened replacement for ``prediction._run_forecast_subprocess``."""
    return run_hardened_forecast_subprocess(
        script_code=script_code,
        conditions=conditions,
        base_seed=base_seed,
        repeat_count=repeat_count,
        per_call_cpu_limit=per_call_cpu_limit,
        total_cpu_limit=total_cpu_limit,
        fail_fast=fail_fast,
        python_executable=python_executable,
        air_gapped=air_gapped,
        extra_env=extra_env,
    )


def _execute_sealed_cases_hardened(
    *,
    script_code: str,
    cases: Sequence[ConditionSpec],
    expected_targets: Sequence[str],
    base_seed: int,
    per_call_cpu_limit: float,
    total_cpu_limit: float,
    python_executable: str | None,
    air_gapped: bool,
    extra_env: Mapping[str, str] | None,
    non_negative_by_target: Mapping[str, bool],
) -> tuple[list[dict[str, tuple[float, float, float, float, float]] | None], int]:
    """Run sealed cases in the hardened subprocess, falling back per-case if the worker aborts."""
    try:
        payload = run_hardened_forecast_subprocess(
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
                parsed, is_crash = _parse_sealed_case_output_v3(
                    res.get("output"),
                    expected_targets=expected_targets,
                    case_id=cond.case_id,
                    non_negative_by_target=non_negative_by_target,
                )
                if is_crash:
                    crashes += 1
                    parsed_out.append(None)
                else:
                    parsed_out.append(parsed)
            return parsed_out, crashes
    except Exception:
        pass

    parsed_out = []
    crashes = 0
    for idx, cond in enumerate(cases):
        try:
            payload = run_hardened_forecast_subprocess(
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
            parsed, is_crash = _parse_sealed_case_output_v3(
                res.get("output"),
                expected_targets=expected_targets,
                case_id=cond.case_id,
                non_negative_by_target=non_negative_by_target,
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


def _coerce_envelope_conditions(raw_draws: Sequence[Any]) -> tuple[ConditionSpec, ...]:
    """Normalize plugin-sampled envelope condition dicts or ``ConditionSpec``s."""
    cases: list[ConditionSpec] = []
    for idx, item in enumerate(raw_draws):
        if isinstance(item, ConditionSpec):
            cases.append(item)
        elif isinstance(item, Mapping):
            params = item.get("parameters")
            if (
                isinstance(params, Mapping)
                and ("case_id" in item or "stratum" in item)
            ):
                cases.append(
                    ConditionSpec(
                        case_id=str(item.get("case_id") or f"ENV-{idx + 1:04d}"),
                        stratum=str(item.get("stratum") or "envelope"),
                        parameters=dict(params),
                    )
                )
            else:
                cases.append(
                    ConditionSpec(
                        case_id=f"ENV-{idx + 1:04d}",
                        stratum="envelope",
                        parameters=dict(item),
                    )
                )
        else:
            raise TypeError(
                f"sample_envelope_conditions entry {idx} must be a dict or ConditionSpec, "
                f"got {type(item).__name__}"
            )
    return tuple(cases)


def _call_plugin_sample_envelope_conditions(
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    n_draws: int,
    seed: int,
) -> tuple[ConditionSpec, ...] | None:
    hook = getattr(world_plugin, "sample_envelope_conditions", None)
    if not callable(hook):
        return None
    try:
        raw = hook(world, tier_id, n_draws=int(n_draws), seed=int(seed))
    except (TypeError, AttributeError, ValueError):
        if world is not None or not callable(getattr(world_plugin, "generate_world", None)):
            raise
        fallback_world = world_plugin.generate_world(int(seed), tier_id)
        raw = hook(fallback_world, tier_id, n_draws=int(n_draws), seed=int(seed))
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise TypeError(
            "world_plugin.sample_envelope_conditions must return a sequence of dicts or None"
        )
    if not raw:
        raise ValueError("world_plugin.sample_envelope_conditions returned zero draws")
    return _coerce_envelope_conditions(raw)


def sample_world_envelope_conditions(
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    n_draws: int,
    seed: int,
) -> tuple[ConditionSpec, ...]:
    """Sample envelope conditions via ``world_plugin.sample_envelope_conditions`` or fallback."""
    plugin_draws = _call_plugin_sample_envelope_conditions(
        world_plugin,
        world,
        tier_id,
        n_draws=n_draws,
        seed=seed,
    )
    if plugin_draws is not None:
        return plugin_draws
    envelope = world_plugin.envelope_spec(tier_id)
    return sample_envelope_conditions(envelope, int(n_draws), seed=int(seed))


def compute_world_marginal_null_quantiles(
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    *,
    n_envelope_draws: int = 1_000,
    realizations_per_draw: int = 2,
    seed: int = 99_001,
) -> dict[str, tuple[float, float, float, float, float]]:
    """Compute ``P = 0`` marginal quantiles using ``plugin.sample_envelope_conditions`` when provided.

    Delegates directly to ``workcell.scoring.prediction.compute_marginal_null_quantiles``
    when the plugin hook returns ``None`` so Bioreactor remains bit-identical.
    """
    plugin_draws = _call_plugin_sample_envelope_conditions(
        world_plugin,
        world,
        tier_id,
        n_draws=n_envelope_draws,
        seed=seed,
    )
    if plugin_draws is None:
        return compute_marginal_null_quantiles(
            world_plugin,
            world,
            tier_id,
            n_envelope_draws=n_envelope_draws,
            realizations_per_draw=realizations_per_draw,
            seed=seed,
        )

    targets = world_plugin.prediction_targets
    pooled: dict[str, list[float]] = {t: [] for t in targets}
    for idx, cond in enumerate(plugin_draws):
        r_seeds = derive_seeds(
            int(seed) + 10_000 + idx * int(realizations_per_draw),
            int(realizations_per_draw),
        )
        realized = world_plugin.true_condition_realizations(world, cond, r_seeds)
        for t in targets:
            pooled[t].extend(float(v) for v in realized[t])

    result: dict[str, tuple[float, float, float, float, float]] = {}
    for t in targets:
        qs = np.quantile(np.asarray(pooled[t], dtype=float), QUANTILE_LEVELS)
        result[t] = (float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4]))
    return result


def validate_forecast_script_v3(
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
    world: Any = None,
) -> ForecastValidationResult:
    """Validate an ``LDB-v3.0`` ``predict(condition)`` script in the hardened subprocess."""
    if not isinstance(script_code, str) or not script_code.strip():
        return ForecastValidationResult(
            valid=False,
            errors=("forecast script must be a non-empty Python source string",),
        )

    conditions = sample_world_envelope_conditions(
        world_plugin,
        world,
        tier_id,
        n_draws=n_draws,
        seed=seed,
    )
    expected_targets = world_plugin.prediction_targets
    non_negative_by_target = resolve_target_non_negative_map(
        world_plugin,
        tier_id,
        expected_targets,
        default_non_negative=require_non_negative,
    )

    try:
        payload = run_hardened_forecast_subprocess(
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
            errors=(f"forecast script exceeded execution timeout ({scaled_limit:.1f}s limit)",),
        )
    except Exception as exc:
        return ForecastValidationResult(valid=False, errors=(str(exc),))

    if payload.get("import_error"):
        return ForecastValidationResult(valid=False, errors=(str(payload["import_error"]),))

    results = payload.get("results", [])
    repeat_results = payload.get("repeat_results", [])

    # Enforce per-target non-negativity when targets have mixed TargetSpec.non_negative flags.
    if len(set(non_negative_by_target.values())) > 1:
        for cond, res in zip(conditions, results):
            if res.get("ok"):
                _, err = _validate_mapping_per_target(
                    res.get("output"),
                    expected_targets=expected_targets,
                    case_id=cond.case_id,
                    non_negative_by_target=non_negative_by_target,
                )
                if err is not None:
                    return ForecastValidationResult(valid=False, errors=(err,))
        uniform_non_negative = False
    else:
        uniform_non_negative = (
            next(iter(non_negative_by_target.values()))
            if non_negative_by_target
            else require_non_negative
        )

    return _evaluate_validation_results(
        conditions=conditions,
        expected_targets=expected_targets,
        results=results,
        repeat_results=repeat_results,
        per_call_cpu_limit=per_call_cpu_limit,
        total_cpu_limit=total_cpu_limit,
        require_non_negative=uniform_non_negative,
        sealed_case_count=sealed_case_count,
    )


def score_multi_horizon_predictions(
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
    """Evaluate multi-horizon/multi-target ``P`` using the hardened subprocess runner."""
    resolved_marginal = marginal_quantiles
    if resolved_marginal is None and (script_code is not None or precomputed_predictions is not None):
        resolved_marginal = compute_world_marginal_null_quantiles(
            world_plugin,
            world,
            tier_id,
            seed=seed + 1,
        )
    if script_code is None or precomputed_predictions is not None:
        return _core_score_predictions(
            script_code=script_code,
            world_plugin=world_plugin,
            world=world,
            tier_id=tier_id,
            k_realizations=k_realizations,
            k_oracle_realizations=k_oracle_realizations,
            seed=seed,
            marginal_quantiles=resolved_marginal,
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed,
            per_call_cpu_limit=per_call_cpu_limit,
            total_cpu_limit=total_cpu_limit,
            python_executable=python_executable,
            air_gapped=air_gapped,
            extra_env=extra_env,
            precomputed_predictions=precomputed_predictions,
            require_non_negative=require_non_negative,
            use_cross_fit_oracle=use_cross_fit_oracle,
        )

    cases = world_plugin.sealed_conditions(world, tier_id)
    if not cases:
        raise ValueError("sealed_conditions returned zero cases")
    targets = world_plugin.prediction_targets
    non_negative_by_target = resolve_target_non_negative_map(
        world_plugin,
        tier_id,
        targets,
        default_non_negative=require_non_negative,
    )
    case_preds, crash_count = _execute_sealed_cases_hardened(
        script_code=script_code,
        cases=cases,
        expected_targets=targets,
        base_seed=seed,
        per_call_cpu_limit=per_call_cpu_limit,
        total_cpu_limit=total_cpu_limit,
        python_executable=python_executable,
        air_gapped=air_gapped,
        extra_env=extra_env,
        non_negative_by_target=non_negative_by_target,
    )
    score = _core_score_predictions(
        script_code=None,
        world_plugin=world_plugin,
        world=world,
        tier_id=tier_id,
        k_realizations=k_realizations,
        k_oracle_realizations=k_oracle_realizations,
        seed=seed,
        marginal_quantiles=resolved_marginal,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
        per_call_cpu_limit=per_call_cpu_limit,
        total_cpu_limit=total_cpu_limit,
        precomputed_predictions=case_preds,
        require_non_negative=False,
        use_cross_fit_oracle=use_cross_fit_oracle,
    )
    if score.crash_count != crash_count:
        return type(score)(
            p_score=score.p_score,
            textbook_p=score.textbook_p,
            surprise_p=score.surprise_p,
            per_target_p=score.per_target_p,
            case_bootstrap_ci=score.case_bootstrap_ci,
            crash_count=crash_count,
            total_cases=score.total_cases,
            missing_script=score.missing_script,
            outer_p=getattr(score, "outer_p", score.surprise_p),
            n_cases=getattr(score, "n_cases", score.total_cases),
            is_descriptor_only=getattr(score, "is_descriptor_only", True),
            textbook_oracle_p=getattr(score, "textbook_oracle_p", None),
            outer_oracle_p=getattr(score, "outer_oracle_p", None),
            p_eval_se=getattr(score, "p_eval_se", 0.0),
            textbook_p_norm=getattr(score, "textbook_p_norm", None),
            outer_p_norm=getattr(score, "outer_p_norm", None),
        )
    return score


from .p_diagnostics import compute_prediction_tail_diagnostics

validate_forecast_script = validate_forecast_script_v3
score_predictions = score_multi_horizon_predictions

__all__ = [
    "_HARDENED_SUBPROCESS_RUNNER_CODE",
    "_run_forecast_subprocess",
    "compute_prediction_tail_diagnostics",
    "compute_world_marginal_null_quantiles",
    "resolve_target_non_negative_map",
    "run_hardened_forecast_subprocess",
    "sample_world_envelope_conditions",
    "score_multi_horizon_predictions",
    "score_predictions",
    "validate_forecast_script",
    "validate_forecast_script_v3",
]
