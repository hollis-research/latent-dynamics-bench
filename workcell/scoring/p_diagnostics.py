"""Non-breaking tail-blowup and unclipped diagnostics for prediction score ``P``.

Computes unclipped skill means, clipping rates, catastrophic blowup counts,
per-target max median errors, and constant-output collapse flags without
mutating frozen ``workcell.scoring.prediction`` or altering official ``P``.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..types import QUANTILE_LEVELS, ConditionSpec
from ..world_api import WorldPlugin
from .decision import derive_seeds
from .prediction import (
    DEFAULT_ORACLE_REALIZATIONS_K,
    DEFAULT_SEALED_REALIZATIONS_K,
    MAX_CPU_SECONDS_PER_CALL,
    MAX_TOTAL_CPU_SECONDS_SEALED,
    _cross_fit_oracle_pinball_loss,
    _seed_inprocess_rng,
    case_pinball_loss,
)

_QUANTILE_LEVELS_ARR = np.asarray(QUANTILE_LEVELS, dtype=float)


def compute_prediction_tail_diagnostics(
    world_plugin: WorldPlugin,
    world: Any,
    tier_id: str,
    predict_fn: Callable[[Mapping[str, Any]], Mapping[str, Sequence[float]]] | None = None,
    sealed_conditions: Sequence[ConditionSpec] | None = None,
    *,
    script_code: str | None = None,
    precomputed_predictions: Sequence[Mapping[str, Sequence[float]] | None] | None = None,
    realized_by_case: Sequence[Mapping[str, Sequence[float]]]
    | Mapping[str, Mapping[str, Sequence[float]]]
    | None = None,
    marginal_quantiles: Mapping[str, Sequence[float]] | None = None,
    k_realizations: int = DEFAULT_SEALED_REALIZATIONS_K,
    k_oracle_realizations: int | None = None,
    seed: int = 50_000,
    per_call_cpu_limit: float = MAX_CPU_SECONDS_PER_CALL,
    total_cpu_limit: float = MAX_TOTAL_CPU_SECONDS_SEALED,
    python_executable: str | None = None,
    air_gapped: bool = True,
    extra_env: Mapping[str, str] | None = None,
    require_non_negative: bool = True,
    use_cross_fit_oracle: bool = True,
    workstation: Any = None,
    isolation: str = "auto",
    container_image: str | None = None,
) -> dict[str, Any]:
    """Compute non-breaking tail-blowup and unclipped ``P`` diagnostics across sealed cases."""
    from .multi_horizon_p import (
        _execute_sealed_cases_hardened,
        _parse_sealed_case_output_v3,
        compute_world_marginal_null_quantiles,
        resolve_target_non_negative_map,
    )

    cases = tuple(sealed_conditions) if sealed_conditions is not None else tuple(
        world_plugin.sealed_conditions(world, tier_id)
    )
    if not cases:
        raise ValueError("sealed_conditions returned zero cases")

    targets = tuple(str(t) for t in world_plugin.prediction_targets)
    n_cases = len(cases)

    if predict_fn is None and script_code is None and precomputed_predictions is None:
        return {
            "p_unclipped_mean": -100.0,
            "clipped_case_count": 0,
            "clipped_case_fraction": 0.0,
            "catastrophic_blowup_count": 0,
            "max_abs_error_by_target": {t: None for t in targets},
            "constant_prediction_flag": False,
            "total_cases": n_cases,
            "missing_script": True,
        }

    non_negative_by_target = resolve_target_non_negative_map(
        world_plugin,
        tier_id,
        targets,
        default_non_negative=require_non_negative,
    )

    if precomputed_predictions is not None:
        if len(precomputed_predictions) != n_cases:
            raise ValueError("precomputed_predictions length must match sealed_conditions")
        case_preds: list[dict[str, tuple[float, float, float, float, float]] | None] = []
        for cond, pred in zip(cases, precomputed_predictions):
            if pred is None:
                case_preds.append(None)
                continue
            parsed, is_crash = _parse_sealed_case_output_v3(
                pred,
                expected_targets=targets,
                case_id=cond.case_id,
                non_negative_by_target=non_negative_by_target,
            )
            case_preds.append(None if is_crash else parsed)
    elif predict_fn is not None:
        case_preds = []
        total_cpu = 0.0
        for idx, cond in enumerate(cases):
            _seed_inprocess_rng((int(seed) + idx * 1009) & 0x7FFFFFFF)
            t0 = time.process_time()
            try:
                raw = predict_fn(dict(cond.parameters))
                cpu_s = time.process_time() - t0
            except Exception:
                total_cpu += time.process_time() - t0
                case_preds.append(None)
                continue
            total_cpu += cpu_s
            if cpu_s > per_call_cpu_limit or total_cpu > total_cpu_limit or not isinstance(raw, Mapping):
                case_preds.append(None)
                continue
            parsed, is_crash = _parse_sealed_case_output_v3(
                raw,
                expected_targets=targets,
                case_id=cond.case_id,
                non_negative_by_target=non_negative_by_target,
            )
            case_preds.append(None if is_crash else parsed)
    else:
        assert script_code is not None
        case_preds, _ = _execute_sealed_cases_hardened(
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
            workstation=workstation,
            isolation=isolation,
            container_image=container_image,
        )

    marg = (
        {str(t): tuple(float(q) for q in marginal_quantiles[t]) for t in targets}
        if marginal_quantiles is not None
        else compute_world_marginal_null_quantiles(world_plugin, world, tier_id, seed=seed + 1)
    )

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

    l0_by_target: dict[str, np.ndarray] = {t: np.zeros(n_cases, dtype=float) for t in targets}
    lstar_by_target: dict[str, np.ndarray] = {t: np.zeros(n_cases, dtype=float) for t in targets}
    realized_maps: list[dict[str, np.ndarray]] = []

    for idx, cond in enumerate(cases):
        raw_realized: Mapping[str, Sequence[float]] | None = None
        if isinstance(realized_by_case, Mapping):
            raw_realized = realized_by_case.get(cond.case_id)
        elif isinstance(realized_by_case, Sequence) and idx < len(realized_by_case):
            raw_realized = realized_by_case[idx]
        if raw_realized is None:
            eval_seeds = derive_seeds(seed + 100_000 + idx * int(k_realizations), int(k_realizations))
            raw_realized = world_plugin.true_condition_realizations(world, cond, eval_seeds)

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
            y_eval = np.asarray(raw_realized[t], dtype=float)
            case_y_eval[t] = y_eval
            l0_by_target[t][idx] = case_pinball_loss(y_eval, marg[t])
            if use_cross_fit:
                lstar_by_target[t][idx] = _cross_fit_oracle_pinball_loss(y_eval)
            else:
                assert oracle_realized is not None
                y_oracle = np.asarray(oracle_realized[t], dtype=float)
                q_star = np.quantile(y_oracle, _QUANTILE_LEVELS_ARR)
                lstar_by_target[t][idx] = case_pinball_loss(y_eval, q_star)
        realized_maps.append(case_y_eval)

    deltas: dict[str, float] = {}
    for t in targets:
        delta = float(np.mean(l0_by_target[t] - lstar_by_target[t]))
        deltas[t] = delta if delta > 0.0 else 1e-12

    case_unclipped_means = np.empty(n_cases, dtype=float)
    clipped_case_count = 0
    catastrophic_blowup_count = 0
    max_abs_error_by_target: dict[str, float | None] = {t: None for t in targets}
    q50_values_by_target: dict[str, list[float]] = {t: [] for t in targets}

    for idx, pred in enumerate(case_preds):
        case_skills_raw: list[float] = []
        case_clipped = False
        case_blowup = False
        case_y_eval = realized_maps[idx]
        for t in targets:
            if pred is None or t not in pred:
                case_skills_raw.append(-1.0)
                continue
            y_eval = case_y_eval[t]
            loss_it = case_pinball_loss(y_eval, pred[t])
            raw_skill = float((l0_by_target[t][idx] - loss_it) / deltas[t])
            case_skills_raw.append(raw_skill)
            if raw_skill < -1.0:
                case_clipped = True

            q50 = float(pred[t][2])
            q50_values_by_target[t].append(q50)
            true_median = float(np.median(y_eval))
            q25_true, q75_true = np.quantile(y_eval, [0.25, 0.75])
            iqr = float(q75_true - q25_true)
            abs_err = abs(q50 - true_median)
            prev_max = max_abs_error_by_target[t]
            max_abs_error_by_target[t] = abs_err if prev_max is None else max(prev_max, abs_err)
            if raw_skill < -10.0 or abs_err > 10.0 * max(iqr, 1e-6):
                case_blowup = True

        case_unclipped_means[idx] = float(np.mean(case_skills_raw))
        if case_clipped:
            clipped_case_count += 1
        if case_blowup:
            catastrophic_blowup_count += 1

    constant_prediction_flag = bool(
        targets
        and all(
            len(q50_values_by_target[t]) >= 2
            and (max(q50_values_by_target[t]) - min(q50_values_by_target[t])) == 0.0
            for t in targets
        )
    )

    return {
        "p_unclipped_mean": float(100.0 * np.mean(case_unclipped_means)),
        "clipped_case_count": int(clipped_case_count),
        "clipped_case_fraction": float(clipped_case_count / float(n_cases)),
        "catastrophic_blowup_count": int(catastrophic_blowup_count),
        "max_abs_error_by_target": max_abs_error_by_target,
        "constant_prediction_flag": constant_prediction_flag,
        "total_cases": int(n_cases),
        "missing_script": False,
    }


__all__ = ["compute_prediction_tail_diagnostics"]
