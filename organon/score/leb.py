"""Frozen O-008b-D12 Lab-Equivalent Budget (LEB) scoring and aggregation."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

POSITIVE_MULTIPLIERS: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
HEADROOM_THRESHOLD: float = 0.95
HEADROOM_MIN_WORLDS: int = 5
HEADROOM_TOTAL_WORLDS: int = 7

LEB_STATUSES: tuple[str, ...] = (
    "below_no_data",
    "at_no_data",
    "interior",
    "right_censored",
)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"invalid {name}: expected finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"invalid {name}: must be finite")
    return result


def _nonneg_extended(value: Any, name: str, *, allow_inf: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"invalid {name}: expected real number")
    result = float(value)
    if math.isnan(result) or result < 0.0:
        raise ValueError(f"invalid {name}: must be non-negative")
    if math.isinf(result) and not allow_inf:
        raise ValueError(f"invalid {name}: must be finite")
    return 0.0 if result == 0.0 else result


def _format_multiplier(value: float) -> str:
    if math.isinf(value):
        return "inf"
    if value == 0.0:
        return "0"
    rounded = round(value)
    if abs(value - rounded) <= 1e-12 and abs(value) < 1e9:
        return str(int(rounded))
    return f"{value:.4g}"


def _format_interval_label(lower: float, upper: float) -> str:
    if math.isinf(upper):
        return f">={_format_multiplier(lower)}x"
    if lower == upper:
        return f"{_format_multiplier(lower)}x"
    return f"[{_format_multiplier(lower)}x, {_format_multiplier(upper)}x]"


def _median_sorted_1d(sorted_values: list[float]) -> float:
    n = len(sorted_values)
    mid = n // 2
    if n % 2 == 1:
        return sorted_values[mid]
    left, right = sorted_values[mid - 1], sorted_values[mid]
    if math.isinf(left) or math.isinf(right):
        return float("inf")
    return 0.5 * (left + right)


def _median_axis1_with_inf(values: np.ndarray) -> np.ndarray:
    sorted_vals = np.sort(values, axis=1)
    n = sorted_vals.shape[1]
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[:, mid]
    left = sorted_vals[:, mid - 1]
    right = sorted_vals[:, mid]
    both_finite = np.isfinite(left) & np.isfinite(right)
    out = np.full(sorted_vals.shape[0], np.inf, dtype=np.float64)
    out[both_finite] = 0.5 * (left[both_finite] + right[both_finite])
    return out


def _quantile_with_inf(values: np.ndarray, q: float) -> float:
    """Exact linear-interpolated quantile supporting +inf without NaN warnings."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("quantile q must lie in [0, 1]")
    n = int(values.size)
    if n == 0:
        raise ValueError("cannot compute quantile of empty array")
    sorted_vals = np.sort(values)
    idx = q * (n - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    left = float(sorted_vals[lo])
    right = float(sorted_vals[hi])
    if lo == hi:
        return left
    if math.isinf(left) or math.isinf(right):
        return float("inf")
    return left + (right - left) * (idx - lo)


def isotonic_nondecreasing(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
) -> list[float]:
    """Pool-Adjacent-Violators Algorithm (PAVA) for nondecreasing regression."""
    vals = [_finite(v, "value") for v in values]
    n = len(vals)
    if n == 0:
        if weights is not None and len(weights) != 0:
            raise ValueError("weights length must match values length")
        return []

    if weights is None:
        w = [1.0] * n
    else:
        if len(weights) != n:
            raise ValueError("weights length must match values length")
        w = [_finite(wt, "weight") for wt in weights]
        if any(wt <= 0.0 for wt in w):
            raise ValueError("weights must be strictly positive")

    # Each block stores [weighted_sum, total_weight, count].
    blocks: list[list[float | int]] = []
    for val, wt in zip(vals, w, strict=True):
        blocks.append([val * wt, wt, 1])
        while len(blocks) >= 2:
            prev_sum, prev_wt, _ = blocks[-2]
            curr_sum, curr_wt, _ = blocks[-1]
            if float(prev_sum) / float(prev_wt) > float(curr_sum) / float(curr_wt):
                right_sum, right_wt, right_cnt = blocks.pop()
                blocks[-1][0] = float(blocks[-1][0]) + float(right_sum)
                blocks[-1][1] = float(blocks[-1][1]) + float(right_wt)
                blocks[-1][2] = int(blocks[-1][2]) + int(right_cnt)
            else:
                break

    fitted: list[float] = []
    for block_sum, block_wt, block_cnt in blocks:
        level = float(block_sum) / float(block_wt)
        fitted.extend([level] * int(block_cnt))
    return fitted


def select_reference_lab(
    adaptive_8x_means: Sequence[float],
    *,
    threshold: float = HEADROOM_THRESHOLD,
    min_worlds: int = HEADROOM_MIN_WORLDS,
    expected_worlds: int = HEADROOM_TOTAL_WORLDS,
) -> dict[str, Any]:
    """Apply the preregistered headroom rule to select the gym reference lab.

    The adaptive rung is retained iff its 8x mean is strictly greater than 0.95
    on at least 5 of the 7 frozen public worlds; otherwise the gym switches to
    its preregistered best plan.
    """
    means = [_finite(v, "adaptive_8x_mean") for v in adaptive_8x_means]
    thresh = _finite(threshold, "threshold")
    if expected_worlds <= 0 or min_worlds <= 0 or min_worlds > expected_worlds:
        raise ValueError("invalid headroom world counts")
    if len(means) != expected_worlds:
        raise ValueError(
            f"expected {expected_worlds} public worlds for headroom check, got {len(means)}"
        )

    passing_worlds = sum(1 for v in means if v > thresh)
    passes = passing_worlds >= min_worlds
    selected = "adaptive" if passes else "best_plan"
    return {
        "selected_reference": selected,
        "passes_headroom": passes,
        "passing_worlds": passing_worlds,
        "required_worlds": min_worlds,
        "total_worlds": len(means),
        "threshold": thresh,
        "adaptive_8x_means": means,
    }


def fit_reference_curve(
    multipliers: Sequence[float],
    mean_skills: Sequence[float],
    *,
    zero_skill: float = 0.0,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Fit a nondecreasing isotonic reference curve over positive budget multiples."""
    mults = [_finite(m, "multiplier") for m in multipliers]
    means = [_finite(s, "mean_skill") for s in mean_skills]
    zero_val = _finite(zero_skill, "zero_skill")

    if not mults:
        raise ValueError("multipliers must be non-empty")
    if len(mults) != len(means):
        raise ValueError("multipliers and mean_skills must have the same length")
    if any(m <= 0.0 for m in mults):
        raise ValueError("multipliers must be strictly positive")

    if weights is None:
        raw_weights: list[float] | None = None
        order = sorted(range(len(mults)), key=lambda i: mults[i])
        sorted_weights: list[float] | None = None
    else:
        if len(weights) != len(mults):
            raise ValueError("weights length must match multipliers length")
        raw_weights = [_finite(wt, "weight") for wt in weights]
        if any(wt <= 0.0 for wt in raw_weights):
            raise ValueError("weights must be strictly positive")
        order = sorted(range(len(mults)), key=lambda i: mults[i])
        sorted_weights = [raw_weights[i] for i in order]

    sorted_mults = [mults[i] for i in order]
    for prev_m, next_m in zip(sorted_mults, sorted_mults[1:], strict=False):
        if next_m <= prev_m:
            raise ValueError("multipliers must be strictly distinct")

    sorted_means = [means[i] for i in order]
    fitted = isotonic_nondecreasing(sorted_means, weights=sorted_weights)
    return {
        "multipliers": sorted_mults,
        "raw_means": sorted_means,
        "fitted_skills": fitted,
        "zero_skill": zero_val,
        "max_multiplier": sorted_mults[-1],
        "fitted_endpoint": fitted[-1],
        "weights": sorted_weights,
    }


def world_leb(
    final_skill: float,
    curve: Mapping[str, Any],
    *,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Invert a fitted reference curve under the frozen O-008b-D12 rules."""
    skill = _finite(final_skill, "final_skill")
    tolerance = _finite(tol, "tol")
    if tolerance < 0.0:
        raise ValueError("tol must be non-negative")

    multipliers = [_finite(m, "multiplier") for m in curve["multipliers"]]
    fitted = [_finite(v, "fitted_skill") for v in curve["fitted_skills"]]
    zero_skill = _finite(curve.get("zero_skill", 0.0), "zero_skill")

    if not multipliers or len(multipliers) != len(fitted):
        raise ValueError("curve must have matching non-empty multipliers and fitted_skills")
    if any(m <= 0.0 for m in multipliers):
        raise ValueError("curve multipliers must be strictly positive")
    for prev_m, next_m in zip(multipliers, multipliers[1:], strict=False):
        if next_m <= prev_m:
            raise ValueError("curve multipliers must be strictly increasing")
    for prev_v, next_v in zip(fitted, fitted[1:], strict=False):
        if next_v + tolerance < prev_v:
            raise ValueError("curve fitted_skills must be nondecreasing")

    m_max = multipliers[-1]
    endpoint = fitted[-1]

    def _result(
        *,
        status: str,
        label: str,
        lower: float,
        upper: float,
        point: float | None,
        censored: bool,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "label": label,
            "lower": lower,
            "upper": upper,
            "point": point,
            "censored": censored,
            "is_interval": math.isinf(upper) or (upper > lower),
            "final_skill": skill,
            "zero_skill": zero_skill,
            "fitted_endpoint": endpoint,
            "max_multiplier": m_max,
        }

    # 1. Strictly below the 0x no-data floor (left-censored below 0x).
    if skill < zero_skill - tolerance:
        return _result(
            status="below_no_data",
            label="below no data",
            lower=0.0,
            upper=0.0,
            point=0.0,
            censored=True,
        )

    # 2. Exactly at the 0x no-data floor.
    if abs(skill - zero_skill) <= tolerance:
        return _result(
            status="at_no_data",
            label="0x (at the no-data level)",
            lower=0.0,
            upper=0.0,
            point=0.0,
            censored=False,
        )

    # 3. Strictly above the fitted isotonic endpoint (right-censored >= M_max).
    if skill > endpoint + tolerance:
        return _result(
            status="right_censored",
            label=f">={_format_multiplier(m_max)}x",
            lower=m_max,
            upper=float("inf"),
            point=None,
            censored=True,
        )

    # 4. Strictly between 0x and the first positive grid point: linear in budget.
    if skill < fitted[0] - tolerance:
        denom = fitted[0] - zero_skill
        m_val = multipliers[0] * (skill - zero_skill) / denom
        return _result(
            status="interior",
            label=f"{_format_multiplier(m_val)}x",
            lower=m_val,
            upper=m_val,
            point=m_val,
            censored=False,
        )

    # 5. Within the positive isotonic curve: generalized inverse in log(budget).
    matching = [idx for idx, val in enumerate(fitted) if abs(val - skill) <= tolerance]
    if matching:
        lo_m = multipliers[matching[0]]
        hi_m = multipliers[matching[-1]]
        point = lo_m if matching[0] == matching[-1] else math.sqrt(lo_m * hi_m)
        return _result(
            status="interior",
            label=_format_interval_label(lo_m, hi_m),
            lower=lo_m,
            upper=hi_m,
            point=point,
            censored=False,
        )

    # Strictly between two adjacent distinct isotonic levels: linear in log(m).
    for idx in range(len(fitted) - 1):
        if fitted[idx] < skill < fitted[idx + 1]:
            frac = (skill - fitted[idx]) / (fitted[idx + 1] - fitted[idx])
            log_m = math.log(multipliers[idx]) + frac * (
                math.log(multipliers[idx + 1]) - math.log(multipliers[idx])
            )
            m_val = math.exp(log_m)
            return _result(
                status="interior",
                label=f"{_format_multiplier(m_val)}x",
                lower=m_val,
                upper=m_val,
                point=m_val,
                censored=False,
            )

    raise RuntimeError("unreachable state during LEB curve inversion")


def interval_median(intervals: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Exact interval-aware median [median(lowers), median(uppers)]."""
    if not intervals:
        raise ValueError("intervals must be non-empty")

    lowers: list[float] = []
    uppers: list[float] = []
    for pair in intervals:
        if len(pair) != 2:
            raise ValueError("each interval must be a (lower, upper) pair")
        lo = _nonneg_extended(pair[0], "interval lower", allow_inf=False)
        hi = _nonneg_extended(pair[1], "interval upper", allow_inf=True)
        if lo > hi:
            raise ValueError(f"interval lower ({lo}) exceeds upper ({hi})")
        lowers.append(lo)
        uppers.append(hi)

    lowers.sort()
    uppers.sort()
    med_lower = _median_sorted_1d(lowers)
    med_upper = _median_sorted_1d(uppers)
    right_censored = math.isinf(med_upper)

    if right_censored:
        point: float | None = None
    elif med_lower == med_upper:
        point = med_lower
    elif med_lower > 0.0:
        point = math.sqrt(med_lower * med_upper)
    else:
        point = 0.5 * (med_lower + med_upper)

    return {
        "lower": med_lower,
        "upper": med_upper,
        "point": point,
        "censored": right_censored,
        "right_censored": right_censored,
        "is_interval": right_censored or (med_upper > med_lower),
        "label": _format_interval_label(med_lower, med_upper),
        "count": len(intervals),
    }


def _empty_status_counts() -> dict[str, int]:
    return {status: 0 for status in LEB_STATUSES}


def summarize_model_leb(
    world_lebs_by_gym: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    resamples: int = 10_000,
    seed: int = 1703,
) -> dict[str, Any]:
    """Summarize per-gym and suite-wide LEB with gym-stratified bootstrap CI."""
    if not world_lebs_by_gym:
        raise ValueError("world_lebs_by_gym must be non-empty")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    sorted_gyms = sorted(world_lebs_by_gym)
    total_counts = _empty_status_counts()
    all_intervals: list[tuple[float, float]] = []
    per_gym: dict[str, Any] = {}
    gym_arrays: list[tuple[np.ndarray, np.ndarray]] = []

    for gym in sorted_gyms:
        entries = list(world_lebs_by_gym[gym])
        if not entries:
            raise ValueError(f"gym {gym!r} must contain at least one world LEB")
        gym_counts = _empty_status_counts()
        gym_intervals: list[tuple[float, float]] = []
        for entry in entries:
            status = entry.get("status")
            if status not in gym_counts:
                raise ValueError(f"invalid LEB status {status!r} in gym {gym!r}")
            lo = _nonneg_extended(entry["lower"], "lower", allow_inf=False)
            hi = _nonneg_extended(entry["upper"], "upper", allow_inf=True)
            if lo > hi:
                raise ValueError(f"lower ({lo}) exceeds upper ({hi}) in gym {gym!r}")
            gym_counts[status] += 1
            total_counts[status] += 1
            gym_intervals.append((lo, hi))
            all_intervals.append((lo, hi))

        per_gym[gym] = {
            "world_count": len(entries),
            "median": interval_median(gym_intervals),
            "status_counts": gym_counts,
        }
        gym_arrays.append(
            (
                np.array([lo for lo, _ in gym_intervals], dtype=np.float64),
                np.array([hi for _, hi in gym_intervals], dtype=np.float64),
            )
        )

    # Gym-stratified bootstrap: draw identical world indices within each gym
    # across (lower, upper) bounds and across models sharing the same structure.
    rng = np.random.default_rng(seed)
    boot_lowers_parts: list[np.ndarray] = []
    boot_uppers_parts: list[np.ndarray] = []
    for lowers_arr, uppers_arr in gym_arrays:
        n_worlds = int(lowers_arr.size)
        indices = rng.integers(0, n_worlds, size=(resamples, n_worlds))
        boot_lowers_parts.append(lowers_arr[indices])
        boot_uppers_parts.append(uppers_arr[indices])

    boot_lowers = np.concatenate(boot_lowers_parts, axis=1)
    boot_uppers = np.concatenate(boot_uppers_parts, axis=1)
    med_lowers = _median_axis1_with_inf(boot_lowers)
    med_uppers = _median_axis1_with_inf(boot_uppers)

    ci_lower = _quantile_with_inf(med_lowers, 0.025)
    ci_upper = _quantile_with_inf(med_uppers, 0.975)
    lower_bound_upper = _quantile_with_inf(med_lowers, 0.975)
    upper_bound_lower = _quantile_with_inf(med_uppers, 0.025)

    return {
        "world_count": len(all_intervals),
        "gym_count": len(sorted_gyms),
        "gyms": sorted_gyms,
        "overall_median": interval_median(all_intervals),
        "per_gym": per_gym,
        "bootstrap_ci": {
            "level": 0.95,
            "lower": ci_lower,
            "upper": ci_upper,
            "right_censored": math.isinf(ci_upper),
            "label": _format_interval_label(ci_lower, ci_upper),
            "unit": "world",
            "strata": "gym",
            "resamples": resamples,
            "seed": seed,
            "lower_bound_ci": [ci_lower, lower_bound_upper],
            "upper_bound_ci": [upper_bound_lower, ci_upper],
        },
        "status_counts": total_counts,
    }
