#!/usr/bin/env python3
"""METR Human Expert Time-Horizon Analysis for LDB v1 (Bioreactor rev 2, L1-L3).

Reads structured JSON or CSV expert elicitation responses, aggregates decomposed
subtask (p10, p50, p90) active-hour estimates via seeded log-normal Monte Carlo
convolution, computes per-tier geometric means with exact Student-t log-normal
95% CIs, quantifies inter-rater agreement (ICC(2,1), ICC(2,k), ICC(3,1), IQR),
and fits the METR logistic success-vs-log-horizon curve (T_50 and T_80) for any
AI model given its L1-L3 pass/score profile.

Usage:
    # Generate a ready-to-fill JSON template
    uv run python human_baseline/analyze_human_horizon.py --generate-template

    # Analyze expert responses and fit model time horizons
    uv run python human_baseline/analyze_human_horizon.py responses.json \\
        --model-scores '{"Frontier-A": {"L1": 0.90, "L2": 0.55, "L3": 0.15}}' \\
        --json-out summary.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize, stats

TIERS: tuple[str, ...] = ("L1", "L2", "L3")
SUBTASKS: tuple[str, ...] = (
    "experimental_design",
    "metrology_qc",
    "modeling_analysis",
    "scaleup_optimization",
    "validation_reporting",
)
SUBTASK_LABELS: dict[str, str] = {
    "experimental_design": "Experimental design & scheduling",
    "metrology_qc": "Metrology, QC & fault triage",
    "modeling_analysis": "Data analysis & ODE/mechanistic modeling",
    "scaleup_optimization": "Scale-up optimization & robustness",
    "validation_reporting": "Validation, verification & reporting",
}

Z_90: float = float(stats.norm.ppf(0.90))
LN_4: float = math.log(4.0)
DEFAULT_PRIOR_BETA: float = 1.5  # Typical METR logistic slope in ln(hours)


# ---------------------------------------------------------------------------
# Template generation & data loading (JSON + CSV)
# ---------------------------------------------------------------------------


def build_responses_template() -> dict[str, Any]:
    """Return a clean, self-documenting JSON template for expert responses."""
    return {
        "schema_version": "1.0",
        "benchmark": "LDB v1 · Bioreactor (rev 2, L1-L3)",
        "world_physics_sha256": "1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1",
        "seed_hygiene": "DEV_SEEDS (1001-1010) visible artifacts only; zero VAL/SEALED exposure",
        "units": {
            "subtasks": "active_engineering_hours (fast-clock lab; zero wait time)",
            "holistic_total_hours": "active_engineering_hours",
            "real_world_calendar_weeks": "calendar_weeks",
            "expected_human_d_recipe": "0-100 scale",
            "expected_human_p": "0-100 scale",
        },
        "experts": [
            {
                "expert_id": "E01",
                "credentials": {
                    "degree": "PhD Biochemical Engineering",
                    "role": "Senior MSAT Engineer (USP)",
                    "industrial_years": 7.0,
                    "microbial_fedbatch_years": 5.0,
                    "max_scale_transferred_l": 2000.0,
                    "python_modeling_fluency": "mechanistic_ode_and_qbd",
                    "screening_score": 9,
                },
                "calibration_anchors_months": {
                    "qbd_pc_doe": {"p10": 5.0, "p50": 8.0, "p90": 13.0},
                    "cgmp_tech_transfer_2l_to_2kl": {"p10": 8.0, "p50": 12.0, "p90": 18.0},
                },
                "tiers": {
                    "L1": {
                        "subtasks": {
                            "experimental_design": {"p10": 1.0, "p50": 2.0, "p90": 3.5},
                            "metrology_qc": {"p10": 0.5, "p50": 1.5, "p90": 3.0},
                            "modeling_analysis": {"p10": 2.0, "p50": 4.0, "p90": 7.0},
                            "scaleup_optimization": {"p10": 1.0, "p50": 2.0, "p90": 4.0},
                            "validation_reporting": {"p10": 0.5, "p50": 1.0, "p90": 2.0},
                        },
                        "holistic_total_hours": {"p10": 6.0, "p50": 10.5, "p90": 18.0},
                        "real_world_calendar_weeks": {"p10": 3.0, "p50": 5.0, "p90": 8.0},
                        "expected_human_d_recipe": {"p10": 72.0, "p50": 85.0, "p90": 93.0},
                        "expected_human_p": {"p10": 68.0, "p50": 80.0, "p90": 89.0},
                        "prob_d_recipe_ge_80": 0.75,
                        "primary_bottleneck": "Analytical queue & pilot scheduling",
                    },
                    "L2": {
                        "subtasks": {
                            "experimental_design": {"p10": 2.0, "p50": 3.5, "p90": 6.0},
                            "metrology_qc": {"p10": 2.0, "p50": 4.0, "p90": 7.5},
                            "modeling_analysis": {"p10": 4.0, "p50": 7.5, "p90": 13.0},
                            "scaleup_optimization": {"p10": 2.0, "p50": 4.0, "p90": 7.0},
                            "validation_reporting": {"p10": 1.0, "p50": 2.0, "p90": 3.5},
                        },
                        "holistic_total_hours": {"p10": 12.0, "p50": 21.0, "p90": 34.0},
                        "real_world_calendar_weeks": {"p10": 6.0, "p50": 9.0, "p90": 14.0},
                        "expected_human_d_recipe": {"p10": 65.0, "p50": 80.0, "p90": 90.0},
                        "expected_human_p": {"p10": 62.0, "p50": 76.0, "p90": 86.0},
                        "prob_d_recipe_ge_80": 0.55,
                        "primary_bottleneck": "Single pilot run & lot/assay confounding",
                    },
                    "L3": {
                        "subtasks": {
                            "experimental_design": {"p10": 3.5, "p50": 6.0, "p90": 10.0},
                            "metrology_qc": {"p10": 4.0, "p50": 8.0, "p90": 14.0},
                            "modeling_analysis": {"p10": 7.0, "p50": 13.0, "p90": 22.0},
                            "scaleup_optimization": {"p10": 4.0, "p50": 8.0, "p90": 14.0},
                            "validation_reporting": {"p10": 2.0, "p50": 3.5, "p90": 6.5},
                        },
                        "holistic_total_hours": {"p10": 22.0, "p50": 39.0, "p90": 64.0},
                        "real_world_calendar_weeks": {"p10": 10.0, "p50": 16.0, "p90": 24.0},
                        "expected_human_d_recipe": {"p10": 52.0, "p50": 72.0, "p90": 85.0},
                        "expected_human_p": {"p10": 55.0, "p50": 70.0, "p90": 82.0},
                        "prob_d_recipe_ge_80": 0.30,
                        "primary_bottleneck": "Zero pilot access, 4 AN-3105 aliquots, HCP/HMW cliffs",
                    },
                },
                "realism_ratings_1_to_5": {
                    "vessel_physics": 4,
                    "analytical_queues": 5,
                    "commercial_economics_and_specs": 4,
                    "tier_progression": 5,
                    "dual_scoring_d_and_p": 4,
                },
                "notes": "Template placeholder — replace with real screened expert responses.",
            }
        ],
    }


def write_responses_template(output_path: str | Path) -> Path:
    """Write ``responses_template.json`` to ``output_path`` and return its Path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    template = build_responses_template()
    path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    return path


def _validate_quantile_triplet(
    q: Mapping[str, Any], *, context: str, allow_zero: bool = False
) -> tuple[float, float, float]:
    """Validate and extract ``(p10, p50, p90)`` floats."""
    try:
        p10 = float(q["p10"])
        p50 = float(q["p50"])
        p90 = float(q["p90"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{context}: expected numeric p10, p50, p90; got {q!r}") from exc
    if not (math.isfinite(p10) and math.isfinite(p50) and math.isfinite(p90)):
        raise ValueError(f"{context}: non-finite quantile values {(p10, p50, p90)}")
    if allow_zero:
        if p10 < 0.0:
            raise ValueError(f"{context}: p10 must be >= 0, got {p10}")
    else:
        if p10 <= 0.0:
            raise ValueError(f"{context}: p10 must be > 0 for log-normal hours, got {p10}")
    if not (p10 <= p50 <= p90):
        raise ValueError(f"{context}: quantiles must satisfy p10 <= p50 <= p90, got {(p10, p50, p90)}")
    return p10, p50, p90


def load_expert_responses(path: str | Path) -> dict[str, Any]:
    """Load expert responses from either a JSON file or a tidy CSV file.

    Supported CSV columns:
      ``expert_id,tier,subtask,p10,p50,p90``
    where ``subtask`` is one of ``SUBTASKS``, ``"total"`` (tier total without
    decomposition), ``"holistic_total_hours"``, ``"real_world_calendar_weeks"``,
    ``"expected_human_d_recipe"``, or ``"expected_human_p"``.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Responses file not found: {src}")

    suffix = src.suffix.lower()
    if suffix == ".json":
        payload = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "experts" not in payload:
            raise ValueError(f"{src}: JSON must be an object with an 'experts' list")
        if not isinstance(payload["experts"], list) or len(payload["experts"]) == 0:
            raise ValueError(f"{src}: 'experts' must be a non-empty list")
        return payload

    if suffix == ".csv":
        experts_by_id: dict[str, dict[str, Any]] = {}
        with src.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            required = {"expert_id", "tier", "subtask", "p10", "p50", "p90"}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise ValueError(
                    f"{src}: CSV must include columns {sorted(required)}, got {reader.fieldnames}"
                )
            for row_num, row in enumerate(reader, start=2):
                expert_id = str(row["expert_id"]).strip()
                tier = str(row["tier"]).strip().upper()
                subtask = str(row["subtask"]).strip()
                if not expert_id:
                    raise ValueError(f"{src}:{row_num}: empty expert_id")
                if tier not in TIERS:
                    raise ValueError(f"{src}:{row_num}: unsupported tier {tier!r} (expected {TIERS})")
                triplet = {
                    "p10": float(row["p10"]),
                    "p50": float(row["p50"]),
                    "p90": float(row["p90"]),
                }
                expert = experts_by_id.setdefault(
                    expert_id, {"expert_id": expert_id, "tiers": {}}
                )
                tier_entry = expert["tiers"].setdefault(tier, {})
                if subtask in ("total", "holistic_total_hours"):
                    tier_entry["holistic_total_hours"] = triplet
                elif subtask in (
                    "real_world_calendar_weeks",
                    "expected_human_d_recipe",
                    "expected_human_p",
                ):
                    tier_entry[subtask] = triplet
                else:
                    tier_entry.setdefault("subtasks", {})[subtask] = triplet
        if not experts_by_id:
            raise ValueError(f"{src}: CSV contained zero data rows")
        return {
            "schema_version": "1.0-csv",
            "benchmark": "LDB v1 · Bioreactor (rev 2, L1-L3)",
            "experts": list(experts_by_id.values()),
        }

    raise ValueError(f"Unsupported file extension {suffix!r}; use .json or .csv")


# ---------------------------------------------------------------------------
# Subtask log-normal convolution & summary statistics
# ---------------------------------------------------------------------------


def _stable_seed(base_seed: int, expert_id: str, tier: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{expert_id}:{tier}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def convolve_lognormal_subtasks(
    subtasks: Mapping[str, Mapping[str, Any]],
    *,
    n_draws: int = 10_000,
    seed: int = 42,
    context: str = "subtasks",
) -> dict[str, float]:
    """Convolve independent log-normal subtask estimates into total (p10, p50, p90).

    Each subtask ``k`` is parameterized from ``(p10_k, p50_k, p90_k)`` as:
      ``mu_k = ln(p50_k)``,
      ``sigma_k = (ln(p90_k) - ln(p10_k)) / (2 * z_0.90)``.
    """
    if not subtasks:
        raise ValueError(f"{context}: subtasks mapping cannot be empty")
    if n_draws < 100:
        raise ValueError(f"n_draws must be >= 100, got {n_draws}")

    rng = np.random.default_rng(seed)
    total_samples = np.zeros(n_draws, dtype=np.float64)
    sum_p10 = 0.0
    sum_p50 = 0.0
    sum_p90 = 0.0

    for key in sorted(subtasks.keys()):
        p10, p50, p90 = _validate_quantile_triplet(
            subtasks[key], context=f"{context}.{key}"
        )
        mu = math.log(p50)
        sigma = (math.log(p90) - math.log(p10)) / (2.0 * Z_90)
        if sigma <= 0.0:
            draws = np.full(n_draws, p50, dtype=np.float64)
        else:
            draws = np.exp(rng.normal(mu, sigma, size=n_draws))
        total_samples += draws
        sum_p10 += p10
        sum_p50 += p50
        sum_p90 += p90

    q10, q50, q90 = np.percentile(total_samples, [10.0, 50.0, 90.0])
    return {
        "convolved_p10": float(q10),
        "convolved_p50": float(q50),
        "convolved_p90": float(q90),
        "sum_p10": float(sum_p10),
        "sum_p50": float(sum_p50),
        "sum_p90": float(sum_p90),
    }


def geometric_mean_with_lognormal_ci(
    values: Sequence[float], *, confidence: float = 0.95
) -> dict[str, float | int | None]:
    """Compute geometric mean and exact Student-t log-normal CI for positive values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"All values must be finite and > 0, got {arr.tolist()}")

    n = int(arr.size)
    log_vals = np.log(arr)
    mean_log = float(np.mean(log_vals))
    gm = math.exp(mean_log)

    q25, med, q75 = (float(x) for x in np.percentile(arr, [25.0, 50.0, 75.0]))
    iqr = q75 - q25
    log_q25, log_q75 = (float(x) for x in np.percentile(log_vals, [25.0, 75.0]))

    if n >= 2:
        sd_log = float(np.std(log_vals, ddof=1))
        se_log = sd_log / math.sqrt(n)
        t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
        ci_low = math.exp(mean_log - t_crit * se_log)
        ci_high = math.exp(mean_log + t_crit * se_log)
        gsd = math.exp(sd_log)
    else:
        sd_log = None
        se_log = None
        ci_low = None
        ci_high = None
        gsd = None

    return {
        "n": n,
        "geometric_mean": gm,
        "log_mean": mean_log,
        "log_sd": sd_log,
        "log_se": se_log,
        "geometric_sd": gsd,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "median": med,
        "q25": q25,
        "q75": q75,
        "iqr": iqr,
        "relative_iqr": (iqr / med) if med > 0.0 else None,
        "log_iqr": log_q75 - log_q25,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def compute_icc(matrix: np.ndarray) -> dict[str, float | int | None]:
    """Compute Shrout-Fleiss / McGraw-Wong ICCs on a ``(n_targets, n_raters)`` matrix.

    Rows correspond to targets (e.g. tiers ``L1, L2, L3``) and columns to raters
    (experts), typically measured on ``ln(hours)`` so multiplicative rater scale
    differences are additive.
    """
    y = np.asarray(matrix, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {y.shape}")
    m, k = y.shape
    if m < 2 or k < 2:
        return {
            "n_targets": int(m),
            "n_raters": int(k),
            "icc_2_1": None,
            "icc_2_k": None,
            "icc_3_1": None,
            "icc_3_k": None,
        }

    grand_mean = float(np.mean(y))
    row_means = np.mean(y, axis=1, keepdims=True)
    col_means = np.mean(y, axis=0, keepdims=True)

    ssr = float(k * np.sum((row_means - grand_mean) ** 2))
    ssc = float(m * np.sum((col_means - grand_mean) ** 2))
    sse = float(np.sum((y - row_means - col_means + grand_mean) ** 2))

    msr = ssr / (m - 1)
    msc = ssc / (k - 1)
    mse = sse / ((m - 1) * (k - 1))

    denom_2_1 = msr + (k - 1) * mse + (k / m) * (msc - mse)
    denom_2_k = msr + (msc - mse) / m
    denom_3_1 = msr + (k - 1) * mse
    denom_3_k = msr

    def _safe_div(num: float, den: float) -> float | None:
        if abs(den) < 1e-15:
            return None
        return float(num / den)

    return {
        "n_targets": int(m),
        "n_raters": int(k),
        "icc_2_1": _safe_div(msr - mse, denom_2_1),
        "icc_2_k": _safe_div(msr - mse, denom_2_k),
        "icc_3_1": _safe_div(msr - mse, denom_3_1),
        "icc_3_k": _safe_div(msr - mse, denom_3_k),
    }


# ---------------------------------------------------------------------------
# METR logistic success-vs-log-horizon fit (T_50 and T_80)
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _normalize_success_rates(
    tier_success: Mapping[str, Any],
    *,
    tiers: Sequence[str],
    pass_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Parse per-tier pass rates (or raw score lists / 0-100 scores) into ``(y, w, as_pct)``."""
    raw_vals: list[float] = []
    weights: list[float] = []
    any_list = False

    for tier in tiers:
        if tier not in tier_success:
            raise ValueError(f"Missing tier {tier!r} in model score profile {dict(tier_success)!r}")
        entry = tier_success[tier]
        if isinstance(entry, (list, tuple)):
            any_list = True
            if len(entry) == 0:
                raise ValueError(f"Tier {tier!r} has an empty trial score list")
            scores = np.asarray(entry, dtype=np.float64)
            if pass_threshold is not None:
                rate = float(np.mean(scores >= pass_threshold))
            else:
                if np.all((scores == 0.0) | (scores == 1.0)):
                    rate = float(np.mean(scores))
                elif np.max(scores) > 1.0:
                    rate = float(np.mean(np.clip(scores / 100.0, 0.0, 1.0)))
                else:
                    rate = float(np.mean(np.clip(scores, 0.0, 1.0)))
            raw_vals.append(rate)
            weights.append(float(len(entry)))
        elif isinstance(entry, Mapping):
            if "pass_rate" in entry:
                raw_vals.append(float(entry["pass_rate"]))
                weights.append(float(entry.get("n_trials", 1.0)))
            elif "passes" in entry and "n_trials" in entry:
                n_t = float(entry["n_trials"])
                if n_t <= 0:
                    raise ValueError(f"Tier {tier!r}: n_trials must be > 0")
                raw_vals.append(float(entry["passes"]) / n_t)
                weights.append(n_t)
            else:
                raise ValueError(
                    f"Tier {tier!r}: dict entry must have 'pass_rate' or ('passes', 'n_trials')"
                )
        else:
            raw_vals.append(float(entry))
            weights.append(1.0)

    y = np.asarray(raw_vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    interpreted_as_percent = False
    if not any_list and np.any(y > 1.0):
        if np.all((y >= 0.0) & (y <= 100.0)):
            y = y / 100.0
            interpreted_as_percent = True
        else:
            raise ValueError(f"Model scores must be in [0, 1] or [0, 100], got {y.tolist()}")
    elif np.any((y < 0.0) | (y > 1.0)):
        raise ValueError(f"Model pass rates must be in [0, 1], got {y.tolist()}")

    return y, w, interpreted_as_percent


def _is_quasi_separated(log_h: np.ndarray, y: np.ndarray) -> bool:
    """Detect monotonic complete/quasi-complete separation where MLE slope diverges."""
    order = np.argsort(log_h)
    y_ord = y[order]
    n_interior = int(np.sum((y_ord > 1e-9) & (y_ord < 1.0 - 1e-9)))
    if n_interior >= 2:
        return False
    # If all points are 0 or 1, or only 1 interior point with 1s before and 0s after,
    # unregularized binomial MLE can drive beta -> +inf.
    if n_interior == 0:
        return True
    # Single interior point: check if everything left is 1 and everything right is 0
    idx = int(np.where((y_ord > 1e-9) & (y_ord < 1.0 - 1e-9))[0][0])
    left_all_one = bool(np.all(y_ord[:idx] >= 1.0 - 1e-9)) if idx > 0 else True
    right_all_zero = bool(np.all(y_ord[idx + 1 :] <= 1e-9)) if idx + 1 < len(y_ord) else True
    return left_all_one and right_all_zero


def _fit_logistic_core(
    log_h: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    reg_strength: float,
    prior_beta: float = DEFAULT_PRIOR_BETA,
) -> tuple[float, float, float]:
    """Minimize (regularized) binomial NLL for p(h) = sigmoid(-beta * (ln h - ln T_50))."""
    mean_lh = float(np.mean(log_h))
    span_lh = max(float(np.max(log_h) - np.min(log_h)), 1.0)
    log_prior_beta = math.log(prior_beta)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        ln_t50 = float(params[0])
        ln_beta = float(params[1])
        beta = math.exp(ln_beta)
        z = -beta * (log_h - ln_t50)
        p = _sigmoid(z)
        # Stable binomial negative log-likelihood: w * (softplus(z) - y * z)
        nll = float(np.sum(w * (np.logaddexp(0.0, z) - y * z)))
        # Gradient wrt z: w * (p - y)
        dz = w * (p - y)
        d_ln_t50 = float(np.sum(dz * beta))
        d_ln_beta = float(np.sum(dz * (-beta * (log_h - ln_t50))))

        if reg_strength > 0.0:
            nll += 0.5 * reg_strength * (ln_beta - log_prior_beta) ** 2
            nll += 0.5 * (reg_strength * 0.01) * ((ln_t50 - mean_lh) / span_lh) ** 2
            d_ln_beta += reg_strength * (ln_beta - log_prior_beta)
            d_ln_t50 += (reg_strength * 0.01) * (ln_t50 - mean_lh) / (span_lh**2)

        return nll, np.array([d_ln_t50, d_ln_beta], dtype=np.float64)

    bounds = [
        (mean_lh - 12.0, mean_lh + 12.0),
        (math.log(0.05), math.log(25.0)),
    ]

    best_res: optimize.OptimizeResult | None = None
    for init_t50_shift in (-0.5, 0.0, 0.5):
        for init_beta in (0.8, 1.5, 3.0):
            x0 = np.array([mean_lh + init_t50_shift * span_lh, math.log(init_beta)], dtype=np.float64)
            res = optimize.minimize(
                loss_and_grad,
                x0,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 500},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

    assert best_res is not None
    ln_t50 = float(best_res.x[0])
    beta = math.exp(float(best_res.x[1]))
    return ln_t50, beta, float(best_res.fun)


def fit_metr_logistic_horizon(
    tier_hours: Mapping[str, float],
    tier_success: Mapping[str, Any],
    *,
    tier_weights: Mapping[str, float] | None = None,
    pass_threshold: float | None = None,
    reg_strength: float | None = None,
    tier_log_se: Mapping[str, float | None] | None = None,
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit METR logistic success-vs-log-horizon curve and compute ``T_50`` & ``T_80``.

    Model:
        ``P(success | h) = 1 / (1 + exp(beta * (ln(h) - ln(T_50))))``, ``beta > 0``.
    Consequently:
        ``T_80 = T_50 * exp(-ln(4) / beta) < T_50``.
    """
    tiers = [t for t in TIERS if t in tier_hours]
    if len(tiers) < 2:
        tiers = sorted(tier_hours.keys(), key=lambda k: float(tier_hours[k]))
    if len(tiers) < 2:
        raise ValueError("Need at least 2 tiers with human hour estimates to fit horizon curve")

    hours = np.asarray([float(tier_hours[t]) for t in tiers], dtype=np.float64)
    if np.any(hours <= 0.0) or np.any(~np.isfinite(hours)):
        raise ValueError(f"All tier hours must be finite and > 0, got {hours.tolist()}")
    log_h = np.log(hours)

    y, w_inferred, interpreted_as_percent = _normalize_success_rates(
        tier_success, tiers=tiers, pass_threshold=pass_threshold
    )
    if tier_weights is not None:
        w = np.asarray([float(tier_weights.get(t, 1.0)) for t in tiers], dtype=np.float64)
    else:
        w = w_inferred

    tier_pass_rates = {t: float(val) for t, val in zip(tiers, y)}

    # Check ceiling / floor saturation
    if bool(np.all(y >= 1.0 - 1e-9)):
        return {
            "status": "censored_above",
            "tiers": tiers,
            "tier_hours": {t: float(h) for t, h in zip(tiers, hours)},
            "tier_pass_rates": tier_pass_rates,
            "input_interpreted_as_percent": interpreted_as_percent,
            "t50_hours": None,
            "t80_hours": None,
            "lower_bound_t50_hours": float(np.max(hours)),
            "beta_ln": None,
            "beta_log2": None,
            "quasi_separated_regularized": False,
            "non_monotonic_warning": False,
        }
    if bool(np.all(y <= 1e-9)):
        return {
            "status": "censored_below",
            "tiers": tiers,
            "tier_hours": {t: float(h) for t, h in zip(tiers, hours)},
            "tier_pass_rates": tier_pass_rates,
            "input_interpreted_as_percent": interpreted_as_percent,
            "t50_hours": None,
            "t80_hours": None,
            "upper_bound_t50_hours": float(np.min(hours)),
            "beta_ln": None,
            "beta_log2": None,
            "quasi_separated_regularized": False,
            "non_monotonic_warning": False,
        }

    quasi_sep = _is_quasi_separated(log_h, y)
    effective_reg = (
        float(reg_strength)
        if reg_strength is not None
        else (0.05 if quasi_sep else 0.0)
    )

    order = np.argsort(log_h)
    y_sorted = y[order]
    non_monotonic = bool(np.any(np.diff(y_sorted) > 1e-9))

    ln_t50, beta, nll = _fit_logistic_core(log_h, y, w, reg_strength=effective_reg)
    t50 = math.exp(ln_t50)
    t80 = t50 * math.exp(-LN_4 / beta)
    pred = _sigmoid(-beta * (log_h - ln_t50))
    brier = float(np.average((pred - y) ** 2, weights=w))

    # Optional Monte Carlo CI propagation across human-horizon log-SE uncertainty
    t50_ci95: list[float] | None = None
    t80_ci95: list[float] | None = None
    if tier_log_se is not None and bootstrap_n > 0:
        ses = np.asarray(
            [float(tier_log_se[t]) if tier_log_se.get(t) is not None else 0.0 for t in tiers],
            dtype=np.float64,
        )
        if np.any(ses > 0.0):
            rng = np.random.default_rng(seed)
            boot_t50: list[float] = []
            boot_t80: list[float] = []
            for _ in range(bootstrap_n):
                lh_draw = log_h + rng.normal(0.0, ses)
                b_ln_t50, b_beta, _ = _fit_logistic_core(
                    lh_draw, y, w, reg_strength=effective_reg
                )
                b_t50 = math.exp(b_ln_t50)
                boot_t50.append(b_t50)
                boot_t80.append(b_t50 * math.exp(-LN_4 / b_beta))
            t50_ci95 = [float(x) for x in np.percentile(boot_t50, [2.5, 97.5])]
            t80_ci95 = [float(x) for x in np.percentile(boot_t80, [2.5, 97.5])]

    return {
        "status": "ok",
        "tiers": tiers,
        "tier_hours": {t: float(h) for t, h in zip(tiers, hours)},
        "tier_pass_rates": tier_pass_rates,
        "predicted_pass_rates": {t: float(p) for t, p in zip(tiers, pred)},
        "input_interpreted_as_percent": interpreted_as_percent,
        "t50_hours": float(t50),
        "t80_hours": float(t80),
        "t50_ci95": t50_ci95,
        "t80_ci95": t80_ci95,
        "beta_ln": float(beta),
        "beta_log2": float(beta * math.log(2.0)),
        "neg_log_likelihood": float(nll),
        "brier_score": float(brier),
        "quasi_separated_regularized": bool(quasi_sep and effective_reg > 0.0),
        "reg_strength": float(effective_reg),
        "non_monotonic_warning": non_monotonic,
    }


# ---------------------------------------------------------------------------
# Full cohort analysis pipeline
# ---------------------------------------------------------------------------


def analyze_human_horizon(
    responses: Mapping[str, Any],
    *,
    aggregation: str = "convolved",
    n_draws: int = 10_000,
    seed: int = 42,
    model_scores: Mapping[str, Mapping[str, Any]] | None = None,
    pass_threshold: float | None = None,
    bootstrap_n: int = 500,
) -> dict[str, Any]:
    """Analyze expert elicitation responses across L1-L3 and optionally fit model horizons."""
    if aggregation not in ("convolved", "sum", "holistic"):
        raise ValueError(f"aggregation must be 'convolved', 'sum', or 'holistic'; got {aggregation!r}")

    experts_raw = responses.get("experts", [])
    if not isinstance(experts_raw, list) or len(experts_raw) == 0:
        raise ValueError("responses['experts'] must be a non-empty list")

    per_expert_records: list[dict[str, Any]] = []
    tier_p50_values: dict[str, list[float]] = {t: [] for t in TIERS}
    tier_p10_values: dict[str, list[float]] = {t: [] for t in TIERS}
    tier_p90_values: dict[str, list[float]] = {t: [] for t in TIERS}
    tier_subtask_p50: dict[str, dict[str, list[float]]] = {
        t: {s: [] for s in SUBTASKS} for t in TIERS
    }
    tier_calendar_weeks_p50: dict[str, list[float]] = {t: [] for t in TIERS}
    tier_d_recipe_p50: dict[str, list[float]] = {t: [] for t in TIERS}
    tier_p_score_p50: dict[str, list[float]] = {t: [] for t in TIERS}
    tier_prob_ge80: dict[str, list[float]] = {t: [] for t in TIERS}
    complete_expert_log_rows: list[list[float]] = []

    for idx, expert in enumerate(experts_raw):
        expert_id = str(expert.get("expert_id", f"E{idx + 1:02d}"))
        tiers_data = expert.get("tiers", {})
        if not isinstance(tiers_data, Mapping):
            raise ValueError(f"Expert {expert_id}: missing 'tiers' mapping")

        expert_tier_summary: dict[str, Any] = {}
        expert_log_by_tier: dict[str, float] = {}

        for tier in TIERS:
            if tier not in tiers_data:
                continue
            tdata = tiers_data[tier]
            subtasks = tdata.get("subtasks")
            holistic = tdata.get("holistic_total_hours")

            conv: dict[str, float] | None = None
            if isinstance(subtasks, Mapping) and len(subtasks) > 0:
                conv = convolve_lognormal_subtasks(
                    subtasks,
                    n_draws=n_draws,
                    seed=_stable_seed(seed, expert_id, tier),
                    context=f"{expert_id}.{tier}.subtasks",
                )
                for s_key, s_val in subtasks.items():
                    _, s_p50, _ = _validate_quantile_triplet(
                        s_val, context=f"{expert_id}.{tier}.subtasks.{s_key}"
                    )
                    tier_subtask_p50[tier].setdefault(s_key, []).append(s_p50)

            holistic_triplet: tuple[float, float, float] | None = None
            if isinstance(holistic, Mapping):
                holistic_triplet = _validate_quantile_triplet(
                    holistic, context=f"{expert_id}.{tier}.holistic_total_hours"
                )

            if aggregation == "holistic" and holistic_triplet is not None:
                eff_p10, eff_p50, eff_p90 = holistic_triplet
            elif aggregation == "sum" and conv is not None:
                eff_p10, eff_p50, eff_p90 = conv["sum_p10"], conv["sum_p50"], conv["sum_p90"]
            elif conv is not None:
                eff_p10, eff_p50, eff_p90 = (
                    conv["convolved_p10"],
                    conv["convolved_p50"],
                    conv["convolved_p90"],
                )
            elif holistic_triplet is not None:
                eff_p10, eff_p50, eff_p90 = holistic_triplet
            else:
                raise ValueError(
                    f"Expert {expert_id} tier {tier}: must provide 'subtasks' or 'holistic_total_hours'"
                )

            tier_p10_values[tier].append(eff_p10)
            tier_p50_values[tier].append(eff_p50)
            tier_p90_values[tier].append(eff_p90)
            expert_log_by_tier[tier] = math.log(eff_p50)

            if isinstance(tdata.get("real_world_calendar_weeks"), Mapping):
                _, w_p50, _ = _validate_quantile_triplet(
                    tdata["real_world_calendar_weeks"],
                    context=f"{expert_id}.{tier}.real_world_calendar_weeks",
                )
                tier_calendar_weeks_p50[tier].append(w_p50)

            if isinstance(tdata.get("expected_human_d_recipe"), Mapping):
                _, d_p50, _ = _validate_quantile_triplet(
                    tdata["expected_human_d_recipe"],
                    context=f"{expert_id}.{tier}.expected_human_d_recipe",
                    allow_zero=True,
                )
                tier_d_recipe_p50[tier].append(d_p50)

            if isinstance(tdata.get("expected_human_p"), Mapping):
                _, p_p50, _ = _validate_quantile_triplet(
                    tdata["expected_human_p"],
                    context=f"{expert_id}.{tier}.expected_human_p",
                    allow_zero=True,
                )
                tier_p_score_p50[tier].append(p_p50)

            if tdata.get("prob_d_recipe_ge_80") is not None:
                tier_prob_ge80[tier].append(float(tdata["prob_d_recipe_ge_80"]))

            expert_tier_summary[tier] = {
                "effective_p10_hours": eff_p10,
                "effective_p50_hours": eff_p50,
                "effective_p90_hours": eff_p90,
                "convolution": conv,
                "holistic_p50_hours": holistic_triplet[1] if holistic_triplet else None,
            }

        per_expert_records.append(
            {
                "expert_id": expert_id,
                "credentials": expert.get("credentials"),
                "tiers": expert_tier_summary,
            }
        )
        if all(t in expert_log_by_tier for t in TIERS):
            complete_expert_log_rows.append([expert_log_by_tier[t] for t in TIERS])

    # Aggregate per-tier stats
    tier_summaries: dict[str, Any] = {}
    tier_gm_hours: dict[str, float] = {}
    tier_log_se: dict[str, float | None] = {}
    rel_iqrs: list[float] = []

    for tier in TIERS:
        vals = tier_p50_values[tier]
        if not vals:
            continue
        p50_stats = geometric_mean_with_lognormal_ci(vals)
        p10_stats = geometric_mean_with_lognormal_ci(tier_p10_values[tier])
        p90_stats = geometric_mean_with_lognormal_ci(tier_p90_values[tier])
        tier_gm_hours[tier] = float(p50_stats["geometric_mean"])
        tier_log_se[tier] = p50_stats["log_se"]  # type: ignore[assignment]
        if p50_stats["relative_iqr"] is not None:
            rel_iqrs.append(float(p50_stats["relative_iqr"]))

        subtask_gms: dict[str, float] = {}
        for s_key, s_vals in tier_subtask_p50[tier].items():
            if s_vals:
                subtask_gms[s_key] = float(
                    geometric_mean_with_lognormal_ci(s_vals)["geometric_mean"]
                )
        subtask_sum = sum(subtask_gms.values())
        subtask_breakdown = {
            s_key: {
                "geometric_mean_hours": gm_h,
                "share_pct": (100.0 * gm_h / subtask_sum) if subtask_sum > 0.0 else 0.0,
            }
            for s_key, gm_h in subtask_gms.items()
        }

        cal_summary = (
            geometric_mean_with_lognormal_ci(tier_calendar_weeks_p50[tier])
            if tier_calendar_weeks_p50[tier]
            else None
        )
        d_summary = (
            {
                "n": len(tier_d_recipe_p50[tier]),
                "mean": float(np.mean(tier_d_recipe_p50[tier])),
                "median": float(np.median(tier_d_recipe_p50[tier])),
                "iqr": float(
                    np.percentile(tier_d_recipe_p50[tier], 75.0)
                    - np.percentile(tier_d_recipe_p50[tier], 25.0)
                ),
            }
            if tier_d_recipe_p50[tier]
            else None
        )
        p_summary = (
            {
                "n": len(tier_p_score_p50[tier]),
                "mean": float(np.mean(tier_p_score_p50[tier])),
                "median": float(np.median(tier_p_score_p50[tier])),
                "iqr": float(
                    np.percentile(tier_p_score_p50[tier], 75.0)
                    - np.percentile(tier_p_score_p50[tier], 25.0)
                ),
            }
            if tier_p_score_p50[tier]
            else None
        )
        prob80_summary = (
            {
                "n": len(tier_prob_ge80[tier]),
                "mean": float(np.mean(tier_prob_ge80[tier])),
                "median": float(np.median(tier_prob_ge80[tier])),
            }
            if tier_prob_ge80[tier]
            else None
        )

        tier_summaries[tier] = {
            "n_experts": p50_stats["n"],
            "geometric_mean_hours": p50_stats["geometric_mean"],
            "lognormal_ci95": [p50_stats["ci95_low"], p50_stats["ci95_high"]],
            "geometric_sd": p50_stats["geometric_sd"],
            "log_se": p50_stats["log_se"],
            "median_hours": p50_stats["median"],
            "q25_hours": p50_stats["q25"],
            "q75_hours": p50_stats["q75"],
            "iqr_hours": p50_stats["iqr"],
            "relative_iqr": p50_stats["relative_iqr"],
            "log_iqr": p50_stats["log_iqr"],
            "min_hours": p50_stats["min"],
            "max_hours": p50_stats["max"],
            "geometric_mean_p10_hours": p10_stats["geometric_mean"],
            "geometric_mean_p90_hours": p90_stats["geometric_mean"],
            "subtask_breakdown": subtask_breakdown,
            "real_world_calendar_weeks": cal_summary,
            "expected_human_d_recipe": d_summary,
            "expected_human_p": p_summary,
            "prob_d_recipe_ge_80": prob80_summary,
        }

    # Inter-rater agreement: (n_tiers x n_complete_experts) on ln(hours)
    if len(complete_expert_log_rows) >= 2:
        # shape (3 tiers, k experts)
        log_matrix = np.asarray(complete_expert_log_rows, dtype=np.float64).T
        icc_stats = compute_icc(log_matrix)
    else:
        icc_stats = {
            "n_targets": len(TIERS),
            "n_raters": len(complete_expert_log_rows),
            "icc_2_1": None,
            "icc_2_k": None,
            "icc_3_1": None,
            "icc_3_k": None,
        }

    # Realism summary if present
    realism_buckets: dict[str, list[float]] = {}
    for expert in experts_raw:
        rr = expert.get("realism_ratings_1_to_5")
        if isinstance(rr, Mapping):
            for k, v in rr.items():
                if v is not None:
                    realism_buckets.setdefault(str(k), []).append(float(v))
    realism_summary = {
        k: {"n": len(vs), "mean": float(np.mean(vs)), "median": float(np.median(vs))}
        for k, vs in realism_buckets.items()
    }

    # Model METR logistic horizon fits
    model_horizons: dict[str, Any] = {}
    if model_scores:
        for model_name, score_profile in model_scores.items():
            model_horizons[str(model_name)] = fit_metr_logistic_horizon(
                tier_gm_hours,
                score_profile,
                pass_threshold=pass_threshold,
                tier_log_se=tier_log_se,
                bootstrap_n=bootstrap_n,
                seed=seed,
            )

    return {
        "benchmark": responses.get("benchmark", "LDB v1 · Bioreactor (rev 2, L1-L3)"),
        "aggregation": aggregation,
        "n_experts_total": len(experts_raw),
        "tiers": tier_summaries,
        "inter_rater_agreement": {
            "scale": "ln(active_hours)",
            **icc_stats,
            "mean_relative_iqr": float(np.mean(rel_iqrs)) if rel_iqrs else None,
        },
        "realism_summary": realism_summary,
        "model_horizons": model_horizons,
        "per_expert": per_expert_records,
    }


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------


def format_markdown_report(summary: Mapping[str, Any]) -> str:
    """Format a crisp, publication-ready Markdown summary table."""
    lines: list[str] = [
        f"# Human Expert Time-Horizon Summary — {summary.get('benchmark', 'LDB v1 · Bioreactor')}",
        "",
        f"- **Experts analyzed:** `{summary['n_experts_total']}` (aggregation: `{summary['aggregation']}`)",
    ]

    ira = summary.get("inter_rater_agreement", {})
    icc21 = ira.get("icc_2_1")
    icc2k = ira.get("icc_2_k")
    mean_riqr = ira.get("mean_relative_iqr")
    if icc21 is not None and icc2k is not None:
        lines.append(
            f"- **Inter-rater agreement (`ln(hours)` across L1–L3, `k={ira['n_raters']}`):** "
            f"`ICC(2,1) = {icc21:.3f}`, `ICC(2,k) = {icc2k:.3f}`, mean relative IQR = `{mean_riqr:.2f}`"
        )
    elif mean_riqr is not None:
        lines.append(f"- **Inter-rater spread:** mean relative IQR = `{mean_riqr:.2f}` (`k < 2` for ICC)")

    lines.extend(
        [
            "",
            "## Per-Tier Active Human Engineering Hours (METR Geometric Mean)",
            "",
            "| Tier | n | GM Hours | 95% Log-Normal CI | GSD | Median [Q25–Q75] | IQR | GM p10 / p90 |",
            "|---|---:|---:|---|---:|---|---:|---|",
        ]
    )

    for tier in TIERS:
        t = summary.get("tiers", {}).get(tier)
        if not t:
            continue
        ci_lo, ci_hi = t["lognormal_ci95"]
        ci_str = f"[{ci_lo:.2f}, {ci_hi:.2f}]" if ci_lo is not None and ci_hi is not None else "n/a"
        gsd_str = f"{t['geometric_sd']:.2f}×" if t["geometric_sd"] is not None else "n/a"
        lines.append(
            f"| **{tier}** | {t['n_experts']} | **{t['geometric_mean_hours']:.2f} h** | {ci_str} | "
            f"{gsd_str} | {t['median_hours']:.2f} [{t['q25_hours']:.2f}–{t['q75_hours']:.2f}] | "
            f"{t['iqr_hours']:.2f} h | {t['geometric_mean_p10_hours']:.2f} / {t['geometric_mean_p90_hours']:.2f} h |"
        )

    model_horizons = summary.get("model_horizons") or {}
    if model_horizons:
        lines.extend(
            [
                "",
                "## METR Logistic Model Time Horizons (`T_50` and `T_80`)",
                "",
                "| Model | Status | L1 / L2 / L3 Pass Rate | `T_50` Hours (95% CI) | `T_80` Hours (95% CI) | Slope (`beta_ln`) |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for name, mh in model_horizons.items():
            rates = " / ".join(
                f"{mh['tier_pass_rates'][t]:.2f}" for t in mh["tiers"]
            )
            if mh["status"] == "ok":
                t50_s = f"{mh['t50_hours']:.2f} h"
                if mh.get("t50_ci95"):
                    t50_s += f" [{mh['t50_ci95'][0]:.2f}, {mh['t50_ci95'][1]:.2f}]"
                t80_s = f"{mh['t80_hours']:.2f} h"
                if mh.get("t80_ci95"):
                    t80_s += f" [{mh['t80_ci95'][0]:.2f}, {mh['t80_ci95'][1]:.2f}]"
                beta_s = f"{mh['beta_ln']:.2f}"
                status_s = "ok (reg)" if mh.get("quasi_separated_regularized") else "ok"
            elif mh["status"] == "censored_above":
                t50_s = f"> {mh['lower_bound_t50_hours']:.2f} h"
                t80_s = "n/a"
                beta_s = "n/a"
                status_s = "censored_above"
            else:
                t50_s = f"< {mh['upper_bound_t50_hours']:.2f} h"
                t80_s = "n/a"
                beta_s = "n/a"
                status_s = "censored_below"
            lines.append(
                f"| `{name}` | {status_s} | {rates} | {t50_s} | {t80_s} | {beta_s} |"
            )

    return "\n".join(lines) + "\n"


def _load_model_scores_arg(raw: str) -> dict[str, dict[str, Any]]:
    candidate = Path(raw)
    if candidate.exists() and candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--model-scores must be a JSON object mapping model_name -> {L1, L2, L3}")
    # Convenience: allow passing a single {"L1": ..., "L2": ..., "L3": ...} dict
    if set(data.keys()).issubset(set(TIERS)):
        return {"model": data}
    return data


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze METR human expert time-horizon elicitations for LDB v1 (Bioreactor L1-L3)."
    )
    parser.add_argument(
        "responses",
        nargs="?",
        help="Path to expert responses (.json or .csv).",
    )
    parser.add_argument(
        "--generate-template",
        nargs="?",
        const="responses_template.json",
        default=None,
        metavar="PATH",
        help="Write a blank/example responses_template.json (default: responses_template.json) and exit.",
    )
    parser.add_argument(
        "--aggregation",
        choices=("convolved", "sum", "holistic"),
        default="convolved",
        help="How to combine each expert's per-tier estimate (default: convolved).",
    )
    parser.add_argument(
        "--n-draws",
        type=int,
        default=10_000,
        help="Monte Carlo draws per expert-tier log-normal subtask convolution (default: 10000).",
    )
    parser.add_argument(
        "--model-scores",
        type=str,
        default=None,
        help="Inline JSON or path to JSON mapping model names to {L1, L2, L3} pass rates or 0-100 scores.",
    )
    parser.add_argument(
        "--pass-threshold",
        type=float,
        default=None,
        help="Optional threshold when --model-scores supplies per-trial numeric score lists.",
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=500,
        help="Monte Carlo draws to propagate human-horizon SE into T_50/T_80 95%% CIs (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible convolution and bootstrap CIs (default: 42).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write full JSON summary output.",
    )
    parser.add_argument(
        "--markdown-out",
        type=str,
        default=None,
        help="Optional path to write Markdown report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.generate_template is not None:
        out_path = write_responses_template(args.generate_template)
        print(f"Wrote expert responses template to {out_path}")
        return 0

    if not args.responses:
        parser.error("Provide a responses (.json/.csv) path or pass --generate-template.")

    responses = load_expert_responses(args.responses)
    model_scores = _load_model_scores_arg(args.model_scores) if args.model_scores else None
    summary = analyze_human_horizon(
        responses,
        aggregation=args.aggregation,
        n_draws=args.n_draws,
        seed=args.seed,
        model_scores=model_scores,
        pass_threshold=args.pass_threshold,
        bootstrap_n=args.bootstrap_n,
    )

    report = format_markdown_report(summary)
    print(report)

    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.markdown_out:
        out_md = Path(args.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
