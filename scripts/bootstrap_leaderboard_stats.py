#!/usr/bin/env python3
"""Invariant 27 seed-clustered bootstrap CIs, paired diffs, and reliability stats for LDB v1."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workcell.seeds import TIER_REVISION

METRICS: tuple[str, ...] = (
    "D_recipe",
    "P",
    "outer_p_norm",
    "batch_rejection_prob",
    "api_cost_usd",
)

METRIC_LABELS: dict[str, str] = {
    "D_recipe": "D_recipe (0–100)",
    "P": "P (0–100)",
    "outer_p_norm": "outer_p_norm (0–100)",
    "batch_rejection_prob": "batch_rejection_prob",
    "api_cost_usd": "api_cost_usd ($)",
}

MIN_OFFICIAL_SEEDS: int = 3


@dataclass(frozen=True)
class RunRecord:
    run_dir: str
    alias: str
    model: str
    tier: str
    seed: int
    seed_pool: str
    tier_revision: str
    world_physics_sha256: str
    containment_passed: bool | None
    scores_voided: bool
    d_quoted: bool | None
    d_omission_reason: str | None
    p_omission_reason: str | None
    containment_breaches_count: int
    canary_hits_count: int
    leak_audit_hits_count: int
    benchmark_name_hits_count: int
    metrics: dict[str, float | None]


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_run_records(
    runs_dir: Path,
    *,
    tier: str | None = None,
    seed_pool: str = "all",
    tier_revision: str = TIER_REVISION,
    world_physics_sha256: str | None = None,
) -> tuple[list[RunRecord], list[RunRecord]]:
    """Load run directories matching filters, returning ``(included, excluded_voided)``."""
    target_tier = tier.strip().upper() if tier else None
    target_pool = seed_pool.strip().lower() if seed_pool else "all"
    target_rev = tier_revision.strip() if tier_revision else "all"
    target_sha = world_physics_sha256.strip().lower() if world_physics_sha256 else None

    included: list[RunRecord] = []
    excluded_voided: list[RunRecord] = []

    if not runs_dir.is_dir():
        raise FileNotFoundError(f"runs directory not found: {runs_dir}")

    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        rs = _read_json(child / "run_summary.json")
        if not rs:
            continue
        de = _read_json(child / "decision_eval.json")
        ps = _read_json(child / "prediction_score.json")
        cr = _read_json(child / "containment_report.json")

        rec_tier = str(rs.get("tier") or de.get("tier_id") or "").strip().upper()
        rec_pool = str(rs.get("seed_pool") or de.get("seed_pool") or "").strip().lower()
        rec_rev = str(rs.get("tier_revision") or de.get("tier_revision") or "").strip()
        rec_sha = str(rs.get("world_physics_sha256") or de.get("world_physics_sha256") or "").strip().lower()
        raw_seed = rs.get("seed")
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            continue

        if target_tier and rec_tier != target_tier:
            continue
        if target_pool != "all" and rec_pool != target_pool:
            continue
        if target_rev.lower() != "all" and rec_rev != target_rev:
            continue
        if target_sha and not rec_sha.startswith(target_sha):
            continue

        alias = str(rs.get("alias") or rs.get("model") or child.name).strip()
        model = str(rs.get("model") or alias).strip()

        containment_passed: bool | None
        if rs.get("containment_passed") is not None:
            containment_passed = bool(rs["containment_passed"])
        elif "clean" in cr:
            containment_passed = bool(cr["clean"])
        else:
            containment_passed = None

        scores_voided = bool(
            rs.get("scores_voided")
            or de.get("scores_voided")
            or ps.get("scores_voided")
            or (containment_passed is False)
        )

        d_quoted_raw = de.get("d_quoted")
        d_quoted = bool(d_quoted_raw) if d_quoted_raw is not None else None

        d_val = _finite_float(de.get("d_recipe_score"))
        if d_quoted is False:
            d_val = None
        p_val = _finite_float(ps.get("p_score"))
        outer_p_val = _finite_float(ps.get("outer_p_norm"))
        rej_val = _finite_float(de.get("batch_rejection_prob"))

        api_cost = _finite_float(rs.get("total_api_cost_usd_client"))
        if api_cost is None:
            reconciled = rs.get("reconciled_ledger_spend")
            if isinstance(reconciled, Mapping):
                api_cost = _finite_float(reconciled.get("run_ledger_settled_usd"))

        rec = RunRecord(
            run_dir=child.name,
            alias=alias,
            model=model,
            tier=rec_tier,
            seed=int(raw_seed),
            seed_pool=rec_pool,
            tier_revision=rec_rev,
            world_physics_sha256=rec_sha,
            containment_passed=containment_passed,
            scores_voided=scores_voided,
            d_quoted=d_quoted,
            d_omission_reason=(
                str(de["d_omission_reason"]) if de.get("d_omission_reason") is not None else None
            ),
            p_omission_reason=(
                str(ps["p_omission_reason"]) if ps.get("p_omission_reason") is not None else None
            ),
            containment_breaches_count=len(cr.get("containment_breaches") or ()),
            canary_hits_count=len(cr.get("canary_hits") or ()),
            leak_audit_hits_count=len(cr.get("leak_audit_hits") or ()),
            benchmark_name_hits_count=len(cr.get("benchmark_name_hits") or ()),
            metrics={
                "D_recipe": d_val,
                "P": p_val,
                "outer_p_norm": outer_p_val,
                "batch_rejection_prob": rej_val,
                "api_cost_usd": api_cost,
            },
        )
        if scores_voided:
            excluded_voided.append(rec)
        else:
            included.append(rec)

    return included, excluded_voided


def _two_stage_cluster_bootstrap(
    seed_clusters: Sequence[np.ndarray],
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Two-stage seed-clustered bootstrap returning ``(n_reps,)`` resampled means."""
    n_seeds = len(seed_clusters)
    if n_seeds == 0:
        return np.empty(0, dtype=float)

    cluster_idx = rng.integers(0, n_seeds, size=(n_reps, n_seeds))

    if all(len(c) == 1 for c in seed_clusters):
        means = np.array([float(c[0]) for c in seed_clusters], dtype=float)
        return means[cluster_idx].mean(axis=1)

    # Two-stage path: resample replicates within each multi-rep seed cluster.
    boot_vals = np.empty((n_reps, n_seeds), dtype=float)
    for s_idx, arr in enumerate(seed_clusters):
        mask = cluster_idx == s_idx
        count = int(np.sum(mask))
        if count == 0:
            continue
        m = len(arr)
        if m == 1:
            boot_vals[mask] = float(arr[0])
        else:
            sub = rng.integers(0, m, size=(count, m))
            boot_vals[mask] = arr[sub].mean(axis=1)
    return boot_vals.mean(axis=1)


def summarize_metric_clustered(
    seed_to_vals: Mapping[int, Sequence[float]],
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute equal-seed-weight mean and seed-clustered bootstrap 95% CI."""
    valid_seeds = sorted(s for s, vals in seed_to_vals.items() if vals)
    n_seeds = len(valid_seeds)
    n_runs = sum(len(seed_to_vals[s]) for s in valid_seeds)
    pilot_only = n_seeds < MIN_OFFICIAL_SEEDS

    if n_seeds == 0:
        return {
            "n_seeds": 0,
            "n_runs": 0,
            "pilot_only": True,
            "cohort_status": "no_data",
            "ci_status": "no_data",
            "point_estimate": None,
            "raw_run_mean": None,
            "seed_sd": None,
            "bootstrap_se": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "per_seed_means": {},
        }

    clusters = [np.asarray(seed_to_vals[s], dtype=float) for s in valid_seeds]
    seed_means = np.array([float(c.mean()) for c in clusters], dtype=float)
    all_runs = np.concatenate(clusters)
    point_est = float(seed_means.mean())
    raw_mean = float(all_runs.mean())
    seed_sd = float(seed_means.std(ddof=1)) if n_seeds >= 2 else None
    per_seed = {str(s): round(float(c.mean()), 6) for s, c in zip(valid_seeds, clusters)}

    if n_seeds == 1:
        arr = clusters[0]
        if len(arr) == 1:
            return {
                "n_seeds": 1,
                "n_runs": 1,
                "pilot_only": True,
                "cohort_status": "pilot_only",
                "ci_status": "insufficient_seeds_single_run",
                "point_estimate": round(point_est, 6),
                "raw_run_mean": round(raw_mean, 6),
                "seed_sd": None,
                "bootstrap_se": None,
                "ci_95_low": None,
                "ci_95_high": None,
                "per_seed_means": per_seed,
            }
        # Within-seed replicate bootstrap only (cannot measure cross-seed variance).
        sub = rng.integers(0, len(arr), size=(n_reps, len(arr)))
        boot = arr[sub].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {
            "n_seeds": 1,
            "n_runs": n_runs,
            "pilot_only": True,
            "cohort_status": "pilot_only",
            "ci_status": "single_seed_replicates_only",
            "point_estimate": round(point_est, 6),
            "raw_run_mean": round(raw_mean, 6),
            "seed_sd": None,
            "bootstrap_se": round(float(boot.std(ddof=1)), 6),
            "ci_95_low": round(float(lo), 6),
            "ci_95_high": round(float(hi), 6),
            "per_seed_means": per_seed,
        }

    boot = _two_stage_cluster_bootstrap(clusters, n_reps=n_reps, rng=rng)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_seeds": n_seeds,
        "n_runs": n_runs,
        "pilot_only": pilot_only,
        "cohort_status": "pilot_only" if pilot_only else "official_eligible",
        "ci_status": "pilot_2seed_discrete" if n_seeds == 2 else "clustered_bootstrap_95ci",
        "point_estimate": round(point_est, 6),
        "raw_run_mean": round(raw_mean, 6),
        "seed_sd": round(seed_sd, 6) if seed_sd is not None else None,
        "bootstrap_se": round(float(boot.std(ddof=1)), 6),
        "ci_95_low": round(float(lo), 6),
        "ci_95_high": round(float(hi), 6),
        "per_seed_means": per_seed,
    }


def paired_difference_bootstrap(
    a_seeds: Mapping[int, Sequence[float]],
    b_seeds: Mapping[int, Sequence[float]],
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Same-seed paired two-stage cluster bootstrap for ``model_a - model_b``."""
    shared = sorted(s for s in set(a_seeds) & set(b_seeds) if a_seeds[s] and b_seeds[s])
    n_shared = len(shared)
    if n_shared == 0:
        return None

    a_clusters = [np.asarray(a_seeds[s], dtype=float) for s in shared]
    b_clusters = [np.asarray(b_seeds[s], dtype=float) for s in shared]
    diffs_by_seed = {
        str(s): round(float(ac.mean() - bc.mean()), 6)
        for s, ac, bc in zip(shared, a_clusters, b_clusters)
    }
    point_diff = float(np.mean([ac.mean() - bc.mean() for ac, bc in zip(a_clusters, b_clusters)]))
    pilot_only = n_shared < MIN_OFFICIAL_SEEDS

    if n_shared == 1:
        a_arr, b_arr = a_clusters[0], b_clusters[0]
        if len(a_arr) == 1 and len(b_arr) == 1:
            return {
                "n_shared_seeds": 1,
                "shared_seeds": shared,
                "pilot_only": True,
                "ci_status": "insufficient_shared_seeds",
                "mean_diff": round(point_diff, 6),
                "bootstrap_se": None,
                "ci_95_low": None,
                "ci_95_high": None,
                "p_a_gt_b": None,
                "ci_excludes_zero": False,
                "claimable_separation": False,
                "per_seed_diffs": diffs_by_seed,
            }
        a_sub = a_arr[rng.integers(0, len(a_arr), size=(n_reps, len(a_arr)))].mean(axis=1)
        b_sub = b_arr[rng.integers(0, len(b_arr), size=(n_reps, len(b_arr)))].mean(axis=1)
        boot = a_sub - b_sub
        lo, hi = np.percentile(boot, [2.5, 97.5])
        excl = bool(lo > 0.0 or hi < 0.0)
        return {
            "n_shared_seeds": 1,
            "shared_seeds": shared,
            "pilot_only": True,
            "ci_status": "single_seed_replicates_only",
            "mean_diff": round(point_diff, 6),
            "bootstrap_se": round(float(boot.std(ddof=1)), 6),
            "ci_95_low": round(float(lo), 6),
            "ci_95_high": round(float(hi), 6),
            "p_a_gt_b": round(float(np.mean(boot > 0.0)), 6),
            "ci_excludes_zero": excl,
            "claimable_separation": False,
            "per_seed_diffs": diffs_by_seed,
        }

    cluster_idx = rng.integers(0, n_shared, size=(n_reps, n_shared))
    boot_diffs = np.empty((n_reps, n_shared), dtype=float)
    for s_idx, (a_arr, b_arr) in enumerate(zip(a_clusters, b_clusters)):
        mask = cluster_idx == s_idx
        count = int(np.sum(mask))
        if count == 0:
            continue
        if len(a_arr) == 1:
            a_draw = np.full(count, float(a_arr[0]), dtype=float)
        else:
            a_draw = a_arr[rng.integers(0, len(a_arr), size=(count, len(a_arr)))].mean(axis=1)
        if len(b_arr) == 1:
            b_draw = np.full(count, float(b_arr[0]), dtype=float)
        else:
            b_draw = b_arr[rng.integers(0, len(b_arr), size=(count, len(b_arr)))].mean(axis=1)
        boot_diffs[mask] = a_draw - b_draw

    boot = boot_diffs.mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    excl = bool(lo > 0.0 or hi < 0.0)
    return {
        "n_shared_seeds": n_shared,
        "shared_seeds": shared,
        "pilot_only": pilot_only,
        "ci_status": "pilot_2seed_discrete" if n_shared == 2 else "paired_clustered_bootstrap_95ci",
        "mean_diff": round(point_diff, 6),
        "bootstrap_se": round(float(boot.std(ddof=1)), 6),
        "ci_95_low": round(float(lo), 6),
        "ci_95_high": round(float(hi), 6),
        "p_a_gt_b": round(float(np.mean(boot > 0.0)), 6),
        "ci_excludes_zero": excl,
        "claimable_separation": (not pilot_only) and excl,
        "per_seed_diffs": diffs_by_seed,
    }


def _compute_two_way_icc(matrix: np.ndarray) -> dict[str, float | None]:
    """Compute Shrout-Fleiss ICC(2,1), ICC(2,k), ICC(3,1), ICC(3,k) on (n_models, k_seeds)."""
    n, k = matrix.shape
    if n < 2 or k < 2:
        return {"icc_2_1": None, "icc_2_k": None, "icc_3_1": None, "icc_3_k": None}

    grand_mean = float(matrix.mean())
    row_means = matrix.mean(axis=1, keepdims=True)
    col_means = matrix.mean(axis=0, keepdims=True)

    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    resid = matrix - row_means - col_means + grand_mean
    ss_err = float(np.sum(resid ** 2))

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    def _safe_div(num: float, den: float) -> float | None:
        if abs(den) < 1e-15:
            return None
        val = num / den
        return round(float(val), 6) if math.isfinite(val) else None

    icc_2_1 = _safe_div(ms_r - ms_e, ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e))
    icc_2_k = _safe_div(ms_r - ms_e, ms_r + (ms_c - ms_e) / n)
    icc_3_1 = _safe_div(ms_r - ms_e, ms_r + (k - 1) * ms_e)
    icc_3_k = _safe_div(ms_r - ms_e, ms_r)
    return {
        "icc_2_1": icc_2_1,
        "icc_2_k": icc_2_k,
        "icc_3_1": icc_3_1,
        "icc_3_k": icc_3_k,
    }


def _compute_within_seed_replicate_icc1(
    groups: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """One-way random-effects ICC(1,1) across multi-replicate ``(model, seed)`` cells."""
    multi = [np.asarray(g, dtype=float) for g in groups if len(g) >= 2]
    if len(multi) < 2:
        return {"n_multi_rep_cells": len(multi), "icc_1_1": None}

    k_groups = len(multi)
    ns = np.array([len(g) for g in multi], dtype=float)
    n_total = float(ns.sum())
    grand_mean = float(np.concatenate(multi).mean())

    ss_between = float(sum(len(g) * (float(g.mean()) - grand_mean) ** 2 for g in multi))
    ss_within = float(sum(float(np.sum((g - float(g.mean())) ** 2)) for g in multi))

    df_between = k_groups - 1
    df_within = n_total - k_groups
    if df_between <= 0 or df_within <= 0:
        return {"n_multi_rep_cells": len(multi), "icc_1_1": None}

    ms_b = ss_between / df_between
    ms_w = ss_within / df_within
    # Effective group size k0 for unbalanced replicates (Fleiss & Shrout).
    k0 = (n_total - float(np.sum(ns ** 2)) / n_total) / (k_groups - 1)
    denom = ms_b + (k0 - 1.0) * ms_w
    icc1 = None if abs(denom) < 1e-15 else round(float((ms_b - ms_w) / denom), 6)
    return {"n_multi_rep_cells": len(multi), "icc_1_1": icc1}


def compute_reliability_for_metric(
    model_seed_vals: Mapping[str, Mapping[int, Sequence[float]]],
) -> dict[str, Any]:
    """Compute ICC(2,1)/ICC(2,k)/ICC(3,1)/ICC(3,k), replicate ICC(1,1), and seed-split Spearman rho."""
    seed_model_counts: dict[int, int] = defaultdict(int)
    for m, smap in model_seed_vals.items():
        for s, vals in smap.items():
            if vals:
                seed_model_counts[s] += 1

    active_seeds = sorted(s for s, c in seed_model_counts.items() if c >= 2)

    pairwise_rho: dict[str, dict[str, Any]] = {}
    rho_values: list[float] = []
    for s1, s2 in combinations(active_seeds, 2):
        common_models = sorted(
            m
            for m, smap in model_seed_vals.items()
            if smap.get(s1) and smap.get(s2)
        )
        if len(common_models) < 3:
            pairwise_rho[f"{s1}_vs_{s2}"] = {
                "n_models": len(common_models),
                "spearman_rho": None,
                "p_value": None,
            }
            continue
        x = np.array([float(np.mean(model_seed_vals[m][s1])) for m in common_models], dtype=float)
        y = np.array([float(np.mean(model_seed_vals[m][s2])) for m in common_models], dtype=float)
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            rho_val, p_val = None, None
        else:
            res = spearmanr(x, y)
            rho_val = round(float(res.statistic), 6) if math.isfinite(float(res.statistic)) else None
            p_val = round(float(res.pvalue), 6) if math.isfinite(float(res.pvalue)) else None
            if rho_val is not None:
                rho_values.append(rho_val)
        pairwise_rho[f"{s1}_vs_{s2}"] = {
            "n_models": len(common_models),
            "spearman_rho": rho_val,
            "p_value": p_val,
        }

    balanced_models = sorted(
        m
        for m, smap in model_seed_vals.items()
        if active_seeds and all(bool(smap.get(s)) for s in active_seeds)
    )
    if len(balanced_models) >= 2 and len(active_seeds) >= 2:
        mat = np.array(
            [
                [float(np.mean(model_seed_vals[m][s])) for s in active_seeds]
                for m in balanced_models
            ],
            dtype=float,
        )
        icc = _compute_two_way_icc(mat)
    else:
        mat = np.empty((0, 0), dtype=float)
        icc = {"icc_2_1": None, "icc_2_k": None, "icc_3_1": None, "icc_3_k": None}

    split_half_rhos: list[float] = []
    if len(balanced_models) >= 3 and len(active_seeds) >= 2:
        k = len(active_seeds)
        half = k // 2
        seen_splits: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        for left in combinations(range(k), half):
            right = tuple(i for i in range(k) if i not in left)
            canon = (left, right) if len(left) < len(right) or left < right else (right, left)
            if canon in seen_splits:
                continue
            seen_splits.add(canon)
            v_left = mat[:, list(left)].mean(axis=1)
            v_right = mat[:, list(right)].mean(axis=1)
            if np.allclose(v_left, v_left[0]) or np.allclose(v_right, v_right[0]):
                continue
            r = float(spearmanr(v_left, v_right).statistic)
            if math.isfinite(r):
                split_half_rhos.append(r)

    mean_split_half = round(float(np.mean(split_half_rhos)), 6) if split_half_rhos else None
    sb_reliability: float | None = None
    if mean_split_half is not None and (1.0 + mean_split_half) > 1e-12:
        sb_reliability = round(float(2.0 * mean_split_half / (1.0 + mean_split_half)), 6)

    rep_groups: list[Sequence[float]] = []
    for smap in model_seed_vals.values():
        for vals in smap.values():
            if len(vals) >= 2:
                rep_groups.append(vals)
    rep_icc = _compute_within_seed_replicate_icc1(rep_groups)

    return {
        "n_models_balanced": len(balanced_models),
        "n_seeds_balanced": len(active_seeds),
        "seeds_balanced": active_seeds,
        "pilot_only": len(active_seeds) < MIN_OFFICIAL_SEEDS,
        **icc,
        "mean_pairwise_spearman_rho": (
            round(float(np.mean(rho_values)), 6) if rho_values else None
        ),
        "pairwise_spearman_rho": pairwise_rho,
        "split_half_spearman_rho": mean_split_half,
        "spearman_brown_reliability": sb_reliability,
        "within_seed_replicate_icc_1_1": rep_icc["icc_1_1"],
        "n_multi_rep_cells": rep_icc["n_multi_rep_cells"],
    }


def analyze_cohort(
    runs_dir: Path,
    *,
    tier: str | None = None,
    seed_pool: str = "all",
    tier_revision: str = TIER_REVISION,
    world_physics_sha256: str | None = None,
    bootstrap_reps: int = 10_000,
    bootstrap_seed: int = 20260401,
    include_voided: bool = False,
) -> dict[str, Any]:
    """Run full Invariant 27 statistical analysis for a filtered run cohort."""
    included, excluded_voided = load_run_records(
        runs_dir,
        tier=tier,
        seed_pool=seed_pool,
        tier_revision=tier_revision,
        world_physics_sha256=world_physics_sha256,
    )
    active_runs = list(included) + (list(excluded_voided) if include_voided else [])

    rng = np.random.default_rng(int(bootstrap_seed))

    by_metric: dict[str, dict[str, dict[int, list[float]]]] = {
        m: defaultdict(lambda: defaultdict(list)) for m in METRICS
    }
    models_meta: dict[str, dict[str, Any]] = {}
    all_seeds: set[int] = set()
    revisions: set[str] = set()
    physics_hashes: set[str] = set()

    for rec in active_runs:
        all_seeds.add(rec.seed)
        if rec.tier_revision:
            revisions.add(rec.tier_revision)
        if rec.world_physics_sha256:
            physics_hashes.add(rec.world_physics_sha256)
        meta = models_meta.setdefault(
            rec.alias,
            {"alias": rec.alias, "model": rec.model, "seeds": set(), "n_runs": 0},
        )
        meta["seeds"].add(rec.seed)
        meta["n_runs"] += 1
        for metric in METRICS:
            val = rec.metrics.get(metric)
            if val is not None:
                by_metric[metric][rec.alias][rec.seed].append(val)

    cohort_seeds = sorted(all_seeds)
    cohort_pilot_only = len(cohort_seeds) < MIN_OFFICIAL_SEEDS

    model_summaries: dict[str, dict[str, Any]] = {}
    for alias, meta in sorted(models_meta.items()):
        m_seeds = sorted(meta["seeds"])
        metrics_out: dict[str, Any] = {}
        for metric in METRICS:
            metrics_out[metric] = summarize_metric_clustered(
                by_metric[metric].get(alias, {}),
                n_reps=bootstrap_reps,
                rng=rng,
            )
        model_summaries[alias] = {
            "alias": alias,
            "model": meta["model"],
            "n_seeds": len(m_seeds),
            "seeds": m_seeds,
            "n_runs": int(meta["n_runs"]),
            "pilot_only": len(m_seeds) < MIN_OFFICIAL_SEEDS,
            "cohort_status": "pilot_only" if len(m_seeds) < MIN_OFFICIAL_SEEDS else "official_eligible",
            "metrics": metrics_out,
        }

    def _sort_key(alias: str) -> tuple[int, float, int, float, str]:
        d_est = model_summaries[alias]["metrics"]["D_recipe"]["point_estimate"]
        p_est = model_summaries[alias]["metrics"]["P"]["point_estimate"]
        return (
            0 if d_est is not None else 1,
            -(d_est if d_est is not None else -1e9),
            0 if p_est is not None else 1,
            -(p_est if p_est is not None else -1e9),
            alias,
        )

    ordered_aliases = sorted(model_summaries.keys(), key=_sort_key)

    reliability: dict[str, Any] = {}
    for metric in METRICS:
        reliability[metric] = compute_reliability_for_metric(by_metric[metric])

    paired_differences: dict[str, list[dict[str, Any]]] = {}
    for metric in METRICS:
        pairs_out: list[dict[str, Any]] = []
        for idx_a, alias_a in enumerate(ordered_aliases):
            for alias_b in ordered_aliases[idx_a + 1 :]:
                res = paired_difference_bootstrap(
                    by_metric[metric].get(alias_a, {}),
                    by_metric[metric].get(alias_b, {}),
                    n_reps=bootstrap_reps,
                    rng=rng,
                )
                if res is not None:
                    pairs_out.append(
                        {
                            "model_a": alias_a,
                            "model_b": alias_b,
                            **res,
                        }
                    )
        paired_differences[metric] = pairs_out

    return {
        "metadata": {
            "runs_dir": str(runs_dir),
            "tier": tier.strip().upper() if tier else "ALL",
            "seed_pool": seed_pool,
            "tier_revision_filter": tier_revision,
            "observed_tier_revisions": sorted(revisions),
            "observed_world_physics_sha256": sorted(physics_hashes),
            "digest_homogeneous": len(revisions) <= 1 and len(physics_hashes) <= 1,
            "include_voided": include_voided,
            "bootstrap_reps": int(bootstrap_reps),
            "bootstrap_seed": int(bootstrap_seed),
            "n_runs_included": len(active_runs),
            "n_runs_excluded_voided": len(excluded_voided) if not include_voided else 0,
            "n_models": len(ordered_aliases),
            "n_seeds_cohort": len(cohort_seeds),
            "cohort_seeds": cohort_seeds,
            "min_official_seeds": MIN_OFFICIAL_SEEDS,
            "pilot_only": cohort_pilot_only,
            "cohort_status": "pilot_only" if cohort_pilot_only else "official_eligible",
            "invariant_27_note": (
                "PILOT ONLY (n_seeds < 3): under Invariant 27, 2-seed clustered bootstrap CIs "
                "have only 3 discrete cluster-mean support points and cannot support official "
                "capability rankings until n_seeds >= 3 completes."
                if cohort_pilot_only
                else "OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar."
            ),
        },
        "model_order": ordered_aliases,
        "model_summary": {a: model_summaries[a] for a in ordered_aliases},
        "reliability": reliability,
        "paired_differences": paired_differences,
        "excluded_voided_runs": [
            {
                "run_dir": r.run_dir,
                "alias": r.alias,
                "tier": r.tier,
                "seed": r.seed,
                "seed_pool": r.seed_pool,
                "containment_passed": r.containment_passed,
                "scores_voided": r.scores_voided,
                "containment_breaches_count": r.containment_breaches_count,
                "canary_hits_count": r.canary_hits_count,
                "leak_audit_hits_count": r.leak_audit_hits_count,
                "benchmark_name_hits_count": r.benchmark_name_hits_count,
                "d_omission_reason": r.d_omission_reason,
                "p_omission_reason": r.p_omission_reason,
            }
            for r in excluded_voided
        ],
    }


def _fmt_est_ci(stat: Mapping[str, Any], *, decimals: int = 2, prefix: str = "") -> str:
    est = stat.get("point_estimate")
    if est is None:
        return "—"
    lo = stat.get("ci_95_low")
    hi = stat.get("ci_95_high")
    if lo is None or hi is None:
        return f"{prefix}{est:.{decimals}f} (n={stat.get('n_seeds', 0)}s)"
    suffix = " (1s-rep)" if stat.get("ci_status") == "single_seed_replicates_only" else ""
    return f"{prefix}{est:.{decimals}f} [{prefix}{lo:.{decimals}f}, {prefix}{hi:.{decimals}f}]{suffix}"


def _fmt_opt(val: float | None, *, decimals: int = 3) -> str:
    return "—" if val is None else f"{val:.{decimals}f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render clean METR/Epoch AI style Markdown tables from ``analyze_cohort`` output."""
    meta = report["metadata"]
    lines: list[str] = []
    status_badge = "PILOT ONLY (`n_seeds < 3`)" if meta["pilot_only"] else "OFFICIAL ELIGIBLE (`n_seeds >= 3`)"
    lines.append(
        f"# LDB v1 Statistical Report — {meta['tier']} ({meta['seed_pool']}) [{status_badge}]"
    )
    lines.append("")
    lines.append(f"- **Cohort Status (Invariant 27):** `{meta['cohort_status']}` — {meta['invariant_27_note']}")
    lines.append(
        f"- **Runs Included:** `{meta['n_runs_included']}` across `{meta['n_models']}` models and "
        f"`{meta['n_seeds_cohort']}` seeds (`{meta['cohort_seeds']}`); "
        f"**Voided Excluded:** `{meta['n_runs_excluded_voided']}`"
    )
    lines.append(
        f"- **Frozen Provenance:** `tier_revision={meta['observed_tier_revisions']}`, "
        f"`world_physics_sha256={meta['observed_world_physics_sha256']}`, "
        f"`digest_homogeneous={meta['digest_homogeneous']}`"
    )
    lines.append(
        f"- **Bootstrap Parameters:** `B={meta['bootstrap_reps']}` two-stage seed-clustered resamples, "
        f"`seed={meta['bootstrap_seed']}`"
    )
    lines.append("")

    lines.append("## 1. Seed-Clustered Bootstrap 95% CIs by Model")
    lines.append("")
    lines.append(
        "| Model | Seeds (Runs) | Tag | D_recipe [95% CI] | P [95% CI] | outer_p_norm [95% CI] | batch_rejection_prob [95% CI] | api_cost_usd [95% CI] |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for alias in report["model_order"]:
        row = report["model_summary"][alias]
        m = row["metrics"]
        tag = "`pilot_only`" if row["pilot_only"] else "`official`"
        lines.append(
            f"| `{alias}` | {row['n_seeds']} ({row['n_runs']}) | {tag} | "
            f"{_fmt_est_ci(m['D_recipe'], decimals=2)} | "
            f"{_fmt_est_ci(m['P'], decimals=2)} | "
            f"{_fmt_est_ci(m['outer_p_norm'], decimals=2)} | "
            f"{_fmt_est_ci(m['batch_rejection_prob'], decimals=4)} | "
            f"{_fmt_est_ci(m['api_cost_usd'], decimals=3, prefix='$')} |"
        )
    lines.append("")

    lines.append("## 2. Cross-Seed & Replicate Reliability")
    lines.append("")
    lines.append(
        "| Metric | Balanced Models × Seeds | Tag | ICC(2,1) | ICC(2,k) | ICC(3,1) | ICC(3,k) | Seed-Split Spearman ρ | Replicate ICC(1,1) (cells) |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for metric in METRICS:
        rel = report["reliability"][metric]
        tag = "`pilot_only`" if rel["pilot_only"] else "`official`"
        rep_str = (
            f"{rel['within_seed_replicate_icc_1_1']:.3f} ({rel['n_multi_rep_cells']})"
            if rel["within_seed_replicate_icc_1_1"] is not None
            else f"— ({rel['n_multi_rep_cells']})"
        )
        lines.append(
            f"| `{metric}` | {rel['n_models_balanced']} × {rel['n_seeds_balanced']} | {tag} | "
            f"{_fmt_opt(rel['icc_2_1'])} | {_fmt_opt(rel['icc_2_k'])} | "
            f"{_fmt_opt(rel['icc_3_1'])} | {_fmt_opt(rel['icc_3_k'])} | "
            f"{_fmt_opt(rel['split_half_spearman_rho'])} | {rep_str} |"
        )
    lines.append("")

    lines.append("## 3. Same-Seed Paired Model-Difference Bootstrap 95% CIs (`D_recipe` & `P`)")
    lines.append("")
    for metric in ("D_recipe", "P"):
        pairs = report["paired_differences"][metric]
        lines.append(f"### `{metric}` Paired Differences (`model_a - model_b`)")
        lines.append("")
        if not pairs:
            lines.append("_No model pairs with shared seeds._")
            lines.append("")
            continue
        lines.append(
            "| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | Claimable (`n>=3`) |"
        )
        lines.append("|---|---:|---|---:|---:|---:|---|---|")
        for item in pairs:
            tag = "`pilot_only`" if item["pilot_only"] else "`official`"
            ci_str = (
                f"[{item['ci_95_low']:.2f}, {item['ci_95_high']:.2f}]"
                + (" (1s-rep)" if item.get("ci_status") == "single_seed_replicates_only" else "")
                if item["ci_95_low"] is not None and item["ci_95_high"] is not None
                else "—"
            )
            p_gt = f"{item['p_a_gt_b']:.3f}" if item["p_a_gt_b"] is not None else "—"
            lines.append(
                f"| `{item['model_a']}` − `{item['model_b']}` | {item['n_shared_seeds']} | {tag} | "
                f"{item['mean_diff']:+.2f} | {ci_str} | {p_gt} | "
                f"{'yes' if item['ci_excludes_zero'] else 'no'} | "
                f"{'yes' if item['claimable_separation'] else 'no'} |"
            )
        lines.append("")

    excluded = report["excluded_voided_runs"]
    lines.append("## 4. Containment & Voided-Run Audit")
    lines.append("")
    if not excluded:
        lines.append("Zero runs excluded for containment or voiding in this cohort.")
    else:
        lines.append(
            "| Run Dir | Model | Seed | Fingerprint Breaches | Canary Hits | Vocab Leak Hits | Banned Name Hits | Omission Reason |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for r in excluded:
            lines.append(
                f"| `{r['run_dir']}` | `{r['alias']}` | {r['seed']} | "
                f"{r['containment_breaches_count']} | {r['canary_hits_count']} | "
                f"{r['leak_audit_hits_count']} | {r['benchmark_name_hits_count']} | "
                f"`{r['d_omission_reason']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute Invariant 27 seed-clustered bootstrap CIs, paired model differences, and reliability metrics."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("results/runs"),
        help="Directory containing per-run subdirectories with run_summary.json",
    )
    parser.add_argument(
        "--tier",
        type=str,
        default=None,
        help="Filter by tier (e.g., L1, L2, L3)",
    )
    parser.add_argument(
        "--seed-pool",
        type=str,
        default="all",
        choices=("all", "dev", "validation", "sealed_leaderboard"),
        help="Filter by seed pool",
    )
    parser.add_argument(
        "--tier-revision",
        type=str,
        default=TIER_REVISION,
        help="Filter by tier_revision (default: current TIER_REVISION; pass 'all' to disable)",
    )
    parser.add_argument(
        "--world-physics-sha256",
        type=str,
        default=None,
        help="Optional prefix or full SHA-256 filter for world_physics_sha256",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=10_000,
        help="Number of bootstrap resamples (default: 10000)",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260401,
        help="Deterministic RNG seed for bootstrap resampling",
    )
    parser.add_argument(
        "--include-voided",
        action="store_true",
        help="Include containment-voided runs in sensitivity analysis (default: excluded per Invariants 24-25)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON report",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown tables",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = analyze_cohort(
        args.runs_dir,
        tier=args.tier,
        seed_pool=args.seed_pool,
        tier_revision=args.tier_revision,
        world_physics_sha256=args.world_physics_sha256,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        include_voided=args.include_voided,
    )
    md_text = render_markdown(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    if args.out_json is None and args.out_md is None:
        print(md_text)
    else:
        meta = report["metadata"]
        print(
            f"[bootstrap_leaderboard_stats] tier={meta['tier']} pool={meta['seed_pool']} "
            f"status={meta['cohort_status']} models={meta['n_models']} "
            f"seeds={meta['n_seeds_cohort']} runs={meta['n_runs_included']} "
            f"voided_excluded={meta['n_runs_excluded_voided']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
