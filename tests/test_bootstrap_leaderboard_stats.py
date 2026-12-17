"""Unit tests for scripts/bootstrap_leaderboard_stats.py.

Covers:
  1. Two-way linear mixed-effects / pooled-residual Student-t inference
     (`score ~ model + (1 | seed)`) and Holm-Bonferroni step-down exactness & monotonicity.
  2. Replicate-averaging cluster discipline and unbalanced cell-mean OLS fallback.
  3. Exact/Satterthwaite analytical 95% CIs for ICC(2,1), ICC(2,k), ICC(3,1), ICC(3,k),
     and replicate ICC(1,1) (McGraw & Wong 1996 / Shrout & Fleiss 1979).
  4. Backwards compatibility of analyze_cohort JSON schema and Markdown rendering,
     including the S <= 4 small-seed discrete bootstrap caveat.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import f as f_dist, t as t_dist

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bootstrap_leaderboard_stats as bls


# ---------------------------------------------------------------------------
# 1. Holm-Bonferroni step-down exactness & monotonicity
# ---------------------------------------------------------------------------


def test_holm_bonferroni_exact_and_monotone() -> None:
    raw = [0.004, 0.04, 0.015, 0.20, 0.001, None]
    adj = bls.holm_bonferroni_adjust(raw)

    # 5 valid hypotheses sorted: 0.001 (x5=0.005), 0.004 (x4=0.016),
    # 0.015 (x3=0.045), 0.04 (x2=0.08), 0.20 (x1=0.20)
    assert adj[4] == pytest.approx(0.005, abs=1e-12)
    assert adj[0] == pytest.approx(0.016, abs=1e-12)
    assert adj[2] == pytest.approx(0.045, abs=1e-12)
    assert adj[1] == pytest.approx(0.080, abs=1e-12)
    assert adj[3] == pytest.approx(0.200, abs=1e-12)
    assert adj[5] is None

    # Enforce cumulative-max step-down monotonicity when (m-rank)*p decreases
    raw_nonmono = [0.010, 0.011, 0.012]
    # Sorted products: 3*0.010=0.030, 2*0.011=0.022 -> cummax 0.030, 1*0.012=0.012 -> cummax 0.030
    adj_nonmono = bls.holm_bonferroni_adjust(raw_nonmono)
    assert adj_nonmono == [
        pytest.approx(0.030, abs=1e-12),
        pytest.approx(0.030, abs=1e-12),
        pytest.approx(0.030, abs=1e-12),
    ]

    # Monotonicity invariant: p_i <= p_j => p_holm_i <= p_holm_j and p_i <= p_holm_i <= 1.0
    rng = np.random.default_rng(42)
    random_p = rng.uniform(0.0, 0.5, size=21).tolist()
    random_holm = bls.holm_bonferroni_adjust(random_p)
    for p, ph in zip(random_p, random_holm):
        assert ph is not None
        assert p <= ph <= 1.0
    order = np.argsort(random_p)
    sorted_holm = [random_holm[i] for i in order]
    assert all(sorted_holm[i] <= sorted_holm[i + 1] + 1e-15 for i in range(len(sorted_holm) - 1))


# ---------------------------------------------------------------------------
# 2. Pooled-residual mixed-effects Student-t exactness & cluster discipline
# ---------------------------------------------------------------------------


def test_pooled_residual_student_t_exact_balanced() -> None:
    # Balanced M=4 models x S=3 seeds -> df_err = (4-1)*(3-1) = 6
    data = {
        "mA": {1: [90.0], 2: [85.0], 3: [95.0]},
        "mB": {1: [80.0], 2: [76.0], 3: [84.0]},
        "mC": {1: [60.0], 2: [54.0], 3: [66.0]},
        "mD": {1: [58.0], 2: [55.0], 3: [61.0]},
    }
    models = ["mA", "mB", "mC", "mD"]
    mat = np.array([[data[m][s][0] for s in (1, 2, 3)] for m in models], dtype=float)
    gm = mat.mean()
    rm = mat.mean(axis=1, keepdims=True)
    cm = mat.mean(axis=0, keepdims=True)
    ss_err = float(np.sum((mat - rm - cm + gm) ** 2))
    df_err = (4 - 1) * (3 - 1)
    ms_err = ss_err / df_err
    se_expected = math.sqrt(2.0 * ms_err / 3.0)
    t_crit = float(t_dist.ppf(0.975, df_err))

    rng = np.random.default_rng(123)
    pairs = []
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            res = bls.paired_difference_bootstrap(data[a], data[b], n_reps=1000, rng=rng)
            assert res is not None
            pairs.append({"model_a": a, "model_b": b, **res})

    fit = bls.attach_pooled_residual_inference(pairs, data)
    assert fit["balanced"] is True
    assert fit["n_models"] == 4
    assert fit["n_seeds"] == 3
    assert fit["df_err"] == df_err
    assert fit["ms_err"] == pytest.approx(ms_err, abs=1e-6)
    assert fit["n_pairs_tested"] == 6

    for item in pairs:
        delta = float(
            np.mean([data[item["model_a"]][s][0] - data[item["model_b"]][s][0] for s in (1, 2, 3)])
        )
        t_exp = delta / se_expected
        p_exp = float(2.0 * t_dist.sf(abs(t_exp), df_err))
        assert item["pooled_df"] == df_err
        assert item["pooled_se"] == pytest.approx(se_expected, abs=1e-6)
        assert item["t_stat"] == pytest.approx(t_exp, abs=1e-5)
        assert item["p_raw"] == pytest.approx(p_exp, rel=1e-10)
        assert item["t_ci_95_low"] == pytest.approx(delta - t_crit * se_expected, abs=1e-5)
        assert item["t_ci_95_high"] == pytest.approx(delta + t_crit * se_expected, abs=1e-5)
        assert item["t_ci_95_low"] <= item["mean_diff"] <= item["t_ci_95_high"]
        assert item["p_holm"] is not None
        assert item["p_raw"] <= item["p_holm"] <= 1.0
        assert item["holm_significant_05"] is (item["p_holm"] < 0.05)

    # mA vs mC (+30) must be strongly Holm-significant; mC vs mD (+2) must not be
    by_pair = {(p["model_a"], p["model_b"]): p for p in pairs}
    assert by_pair[("mA", "mC")]["holm_significant_05"] is True
    assert by_pair[("mC", "mD")]["holm_significant_05"] is False


def test_pooled_residual_averages_replicates_per_seed_cell() -> None:
    """Replicates inside a (model, seed) cell must be averaged first so df_err stays (M-1)(S-1)."""
    single_rep = {
        "m1": {1: [80.0], 2: [82.0], 3: [78.0]},
        "m2": {1: [70.0], 2: [73.0], 3: [67.0]},
        "m3": {1: [50.0], 2: [51.0], 3: [49.0]},
    }
    multi_rep = {
        "m1": {1: [78.0, 82.0], 2: [80.0, 82.0, 84.0], 3: [78.0]},
        "m2": {1: [69.0, 71.0], 2: [73.0], 3: [65.0, 69.0]},
        "m3": {1: [50.0], 2: [49.0, 53.0], 3: [49.0]},
    }
    fit_single = bls.fit_two_way_pooled_residual(single_rep)
    fit_multi = bls.fit_two_way_pooled_residual(multi_rep)

    assert fit_multi["balanced"] is True
    assert fit_multi["df_err"] == fit_single["df_err"] == 4
    assert fit_multi["ms_err"] == pytest.approx(fit_single["ms_err"], abs=1e-12)
    assert fit_multi["f_model"] == pytest.approx(fit_single["f_model"], abs=1e-12)


def test_pooled_residual_unbalanced_cell_mean_ols() -> None:
    """Unbalanced matrix (missing cell) should drop df_err by 1 and still compute valid pooled SE."""
    unbalanced = {
        "mA": {1: [90.0], 2: [86.0], 3: [94.0]},
        "mB": {1: [75.0], 2: [72.0], 3: [78.0]},
        "mC": {1: [55.0], 2: [51.0]},  # missing seed 3
    }
    fit = bls.fit_two_way_pooled_residual(unbalanced)
    # 8 cells, rank = 1 + (3-1) + (3-1) = 5 => df_err = 3
    assert fit["balanced"] is False
    assert fit["n_cells"] == 8
    assert fit["df_err"] == 3
    assert fit["ms_err"] is not None and fit["ms_err"] > 0.0

    rng = np.random.default_rng(7)
    pairs = []
    for a, b in [("mA", "mB"), ("mA", "mC"), ("mB", "mC")]:
        res = bls.paired_difference_bootstrap(unbalanced[a], unbalanced[b], n_reps=500, rng=rng)
        assert res is not None
        pairs.append({"model_a": a, "model_b": b, **res})
    summary = bls.attach_pooled_residual_inference(pairs, unbalanced)
    assert summary["df_err"] == 3
    assert summary["n_pairs_tested"] == 3
    # Pair (mA, mB) shares 3 seeds; (mA, mC) shares 2 seeds -> larger SE by sqrt(3/2)
    se_ab = pairs[0]["pooled_se"]
    se_ac = pairs[1]["pooled_se"]
    assert se_ab is not None and se_ac is not None
    assert se_ac / se_ab == pytest.approx(math.sqrt(3.0 / 2.0), rel=1e-5)


# ---------------------------------------------------------------------------
# 3. Exact analytical 95% ICC CIs (McGraw & Wong 1996 / Shrout & Fleiss 1979)
# ---------------------------------------------------------------------------


def test_two_way_icc_cis_shrout_fleiss_table2_benchmark() -> None:
    """Verify exact numerical match against Shrout & Fleiss (1979) Table 2 worked data."""
    mat = np.array(
        [
            [9, 2, 5, 8],
            [6, 1, 3, 2],
            [8, 4, 6, 8],
            [7, 1, 2, 6],
            [10, 5, 6, 9],
            [6, 2, 4, 7],
        ],
        dtype=float,
    )
    res = bls._compute_two_way_icc(mat)

    assert res["icc_2_1"] == pytest.approx(0.2898, abs=1e-4)
    assert res["icc_2_1_ci_95"][0] == pytest.approx(0.0188, abs=2e-4)
    assert res["icc_2_1_ci_95"][1] == pytest.approx(0.7611, abs=2e-4)

    assert res["icc_2_k"] == pytest.approx(0.6201, abs=1e-4)
    assert res["icc_2_k_ci_95"][0] == pytest.approx(0.0711, abs=2e-4)
    assert res["icc_2_k_ci_95"][1] == pytest.approx(0.9272, abs=2e-4)

    assert res["icc_3_1"] == pytest.approx(0.7148, abs=1e-4)
    assert res["icc_3_1_ci_95"][0] == pytest.approx(0.3425, abs=2e-4)
    assert res["icc_3_1_ci_95"][1] == pytest.approx(0.9459, abs=2e-4)

    assert res["icc_3_k"] == pytest.approx(0.9093, abs=1e-4)
    assert res["icc_3_k_ci_95"][0] == pytest.approx(0.6757, abs=2e-4)
    assert res["icc_3_k_ci_95"][1] == pytest.approx(0.9859, abs=2e-4)

    for key in ("icc_2_1", "icc_2_k", "icc_3_1", "icc_3_k"):
        val = res[key]
        lo, hi = res[f"{key}_ci_95"]
        assert lo <= val <= hi


def test_icc_cis_bracket_point_estimates_across_regimes() -> None:
    """All ICC 95% CIs must cleanly bracket point estimates (ci_low <= icc <= ci_high)."""
    rng = np.random.default_rng(2026)
    for noise_sd, seed_sd in [(0.5, 0.2), (3.0, 4.0), (8.0, 2.0)]:
        model_eff = np.linspace(20.0, 90.0, 7)[:, None]
        seed_eff = rng.normal(0.0, seed_sd, size=(1, 4))
        eps = rng.normal(0.0, noise_sd, size=(7, 4))
        mat = model_eff + seed_eff + eps
        res = bls._compute_two_way_icc(mat)
        for key in ("icc_2_1", "icc_2_k", "icc_3_1", "icc_3_k"):
            val = res[key]
            ci = res[f"{key}_ci_95"]
            assert val is not None and ci is not None
            assert ci[0] <= val <= ci[1]
            assert ci[0] < ci[1]

    # Zero-noise perfect agreement edge case
    perfect = np.tile(np.array([[10.0], [40.0], [70.0], [95.0]]), (1, 3))
    res_perf = bls._compute_two_way_icc(perfect)
    for key in ("icc_2_1", "icc_2_k", "icc_3_1", "icc_3_k"):
        assert res_perf[key] == pytest.approx(1.0, abs=1e-6)
        assert res_perf[f"{key}_ci_95"] == [1.0, 1.0]


def test_replicate_icc_1_1_exact_f_ci() -> None:
    """One-way ANOVA ICC(1,1) 95% CI must match exact F-distribution pivots and bracket ICC."""
    groups = [
        [91.0, 89.0, 90.5],
        [75.0, 77.0],
        [52.0, 50.0, 51.0],
        [30.0, 32.0],
        [84.0, 86.0, 85.0],
    ]
    res = bls._compute_within_seed_replicate_icc1(groups)
    assert res["n_multi_rep_cells"] == 5
    icc1 = res["icc_1_1"]
    ci = res["icc_1_1_ci_95"]
    assert icc1 is not None and ci is not None
    assert ci[0] <= icc1 <= ci[1]
    assert 0.9 < icc1 < 1.0

    # Verify exact analytical formula for balanced groups (m=3)
    bal_groups = [[90.0, 92.0, 88.0], [70.0, 74.0, 68.0], [40.0, 44.0, 42.0], [20.0, 18.0, 22.0]]
    res_bal = bls._compute_within_seed_replicate_icc1(bal_groups)
    arr = np.asarray(bal_groups, dtype=float)
    gm = arr.mean()
    means = arr.mean(axis=1)
    ms_b = float(3 * np.sum((means - gm) ** 2)) / 3.0
    ms_w = float(np.sum((arr - means[:, None]) ** 2)) / 8.0
    f_obs = ms_b / ms_w
    fl = f_obs / float(f_dist.ppf(0.975, 3, 8))
    fu = f_obs * float(f_dist.ppf(0.975, 8, 3))
    exp_lo = (fl - 1.0) / (fl + 2.0)
    exp_hi = (fu - 1.0) / (fu + 2.0)
    assert res_bal["icc_1_1_ci_95"][0] == pytest.approx(exp_lo, abs=1e-5)
    assert res_bal["icc_1_1_ci_95"][1] == pytest.approx(exp_hi, abs=1e-5)
    assert res_bal["icc_1_1_ci_95"][0] <= res_bal["icc_1_1"] <= res_bal["icc_1_1_ci_95"][1]


# ---------------------------------------------------------------------------
# 4. End-to-end backwards compatibility & Markdown caveat rendering
# ---------------------------------------------------------------------------


def _write_synthetic_cohort(root: Path, *, seeds: list[int]) -> None:
    models = [
        ("alpha", 92.0, 88.0, 85.0),
        ("beta", 75.0, 72.0, 70.0),
        ("gamma", 45.0, 42.0, 40.0),
    ]
    for s_idx, seed in enumerate(seeds):
        seed_shift = (s_idx - (len(seeds) - 1) / 2.0) * 1.5
        for m_idx, (alias, d_base, p_base, op_base) in enumerate(models):
            eps = ((s_idx + 1) * (m_idx + 1) % 3 - 1) * 0.8
            rdir = root / f"{alias}_L1_s{seed}"
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "run_summary.json").write_text(
                json.dumps(
                    {
                        "alias": alias,
                        "model": f"org/{alias}",
                        "tier": "L1",
                        "seed": seed,
                        "seed_pool": "dev",
                        "tier_revision": "LDB-v2.0",
                        "world_physics_sha256": "deadbeef" * 8,
                        "audit_passed": True,
                        "containment_passed": True,
                        "scores_voided": False,
                        "total_api_cost_usd_client": 0.25 + 0.05 * m_idx,
                    }
                ),
                encoding="utf-8",
            )
            (rdir / "decision_eval.json").write_text(
                json.dumps(
                    {
                        "d_quoted": True,
                        "d_recipe_score": d_base + seed_shift + eps,
                        "batch_rejection_prob": 0.05 + 0.02 * m_idx,
                    }
                ),
                encoding="utf-8",
            )
            (rdir / "prediction_score.json").write_text(
                json.dumps(
                    {
                        "p_score": p_base + seed_shift - eps,
                        "outer_p_norm": op_base + seed_shift + 0.5 * eps,
                    }
                ),
                encoding="utf-8",
            )
            (rdir / "containment_report.json").write_text(
                json.dumps({"clean": True}),
                encoding="utf-8",
            )


def test_end_to_end_backwards_compatibility_and_small_seed_caveat(tmp_path: Path) -> None:
    runs_3s = tmp_path / "runs_3s"
    _write_synthetic_cohort(runs_3s, seeds=[7001, 7002, 7004])

    report = bls.analyze_cohort(runs_3s, tier="L1", bootstrap_reps=500, bootstrap_seed=42)
    # Strict JSON round-trip (no NaN/Infinity)
    encoded = json.dumps(report, allow_nan=False)
    decoded = json.loads(encoded)

    # All legacy top-level keys preserved + new mixed_model section
    for key in (
        "metadata",
        "model_order",
        "model_summary",
        "reliability",
        "mixed_model",
        "paired_differences",
        "excluded_voided_runs",
    ):
        assert key in decoded

    # Legacy reliability keys + new CI keys
    rel_d = decoded["reliability"]["D_recipe"]
    for k in ("icc_2_1", "icc_2_k", "icc_3_1", "icc_3_k"):
        assert rel_d[k] is not None
        ci = rel_d[f"{k}_ci_95"]
        assert isinstance(ci, list) and len(ci) == 2
        assert ci[0] <= rel_d[k] <= ci[1]

    # Legacy pair fields preserved + new pooled-residual + Holm fields
    pairs_d = decoded["paired_differences"]["D_recipe"]
    assert len(pairs_d) == 3
    for pair in pairs_d:
        for legacy_k in (
            "model_a",
            "model_b",
            "n_shared_seeds",
            "mean_diff",
            "bootstrap_se",
            "ci_95_low",
            "ci_95_high",
            "p_a_gt_b",
            "ci_excludes_zero",
            "claimable_separation",
        ):
            assert legacy_k in pair
        for new_k in (
            "pooled_se",
            "pooled_df",
            "t_stat",
            "t_ci_95_low",
            "t_ci_95_high",
            "p_raw",
            "p_holm",
            "holm_significant_05",
        ):
            assert new_k in pair
        assert pair["pooled_df"] == 4
        assert pair["p_raw"] <= pair["p_holm"] <= 1.0

    # Markdown includes S <= 4 caveat, ICC CIs, and outer_p_norm mixed-model table
    md = bls.render_markdown(decoded)
    assert "Small-Seed Bootstrap Caveat (`S = 3 <= 4`)" in md
    assert "S^S = 27" in md
    assert "p_holm" in md
    assert "### `outer_p_norm` Paired Differences" in md
    assert f"{rel_d['icc_2_1']:.3f} [{rel_d['icc_2_1_ci_95'][0]:.2f}, {rel_d['icc_2_1_ci_95'][1]:.2f}]" in md

    # When S >= 5, small-seed caveat should NOT appear
    runs_5s = tmp_path / "runs_5s"
    _write_synthetic_cohort(runs_5s, seeds=[7001, 7002, 7004, 7007, 7009])
    report_5s = bls.analyze_cohort(runs_5s, tier="L1", bootstrap_reps=200, bootstrap_seed=42)
    md_5s = bls.render_markdown(report_5s)
    assert "Small-Seed Bootstrap Caveat" not in md_5s
    assert "p_holm (paired-t)" in md_5s
    assert "Claimable (`Holm, n>=3`)" in md_5s


def test_claimable_requires_holm_and_heteroscedastic_sensitivity() -> None:
    """Claimable separation must require Holm < 0.05 (not raw bootstrap CI), and paired-t sensitivity must resist a single outlier model."""
    # 4 models x 8 seeds: mA and mB are tightly separated (+10 with tiny SD),
    # while mOutlier has extreme variance that inflates the pooled residual s_e.
    data = {
        "mA": {s: [80.0 + 0.3 * s] for s in range(1, 9)},
        "mB": {s: [70.0 + 0.3 * s + (0.4 if s % 2 else -0.4)] for s in range(1, 9)},
        "mC": {s: [69.0 + 0.3 * s + (0.2 if s % 2 else -0.2)] for s in range(1, 9)},
        "mOutlier": {
            1: [-90.0],
            2: [60.0],
            3: [-80.0],
            4: [55.0],
            5: [-75.0],
            6: [50.0],
            7: [-85.0],
            8: [65.0],
        },
    }
    models = ["mA", "mB", "mC", "mOutlier"]
    rng = np.random.default_rng(99)
    pairs = []
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            res = bls.paired_difference_bootstrap(data[a], data[b], n_reps=1000, rng=rng)
            assert res is not None
            pairs.append({"model_a": a, "model_b": b, **res})

    fit = bls.attach_pooled_residual_inference(pairs, data)
    by_pair = {(p["model_a"], p["model_b"]): p for p in pairs}
    ab = by_pair[("mA", "mB")]

    # Raw bootstrap CI excludes 0, but pooled-residual Holm is inflated by mOutlier.
    assert ab["ci_excludes_zero"] is True
    assert ab["bootstrap_claimable_unadjusted"] is True
    assert ab["holm_significant_05"] is False
    # Claimable separation MUST follow primary Holm < 0.05, never raw bootstrap CI alone.
    assert ab["claimable_separation"] is False
    # Heteroscedastic pair-specific paired-t sensitivity cleanly detects mA > mB.
    assert ab["paired_t_df"] == 7
    assert ab["paired_t_p_holm"] is not None and ab["paired_t_p_holm"] < 0.001
    assert ab["paired_t_holm_significant_05"] is True
    assert fit["n_paired_t_holm_significant_05"] >= 1


def test_world_id_filtering_and_run_summary_fallback(tmp_path: Path) -> None:
    """Mixed-world dirs never silently pool; --world-id filters cleanly with run_summary.json fallback."""
    runs_dir = tmp_path / "mixed_runs"
    for wid, d_base in (("bioreactor", 60.0), ("thermal_lattice", 85.0)):
        for seed in (3001, 3002, 3003):
            rdir = runs_dir / f"{wid}_alpha_s{seed}"
            rdir.mkdir(parents=True, exist_ok=True)
            # Only write run_summary.json (no standalone decision_eval.json / prediction_score.json / containment_report.json)
            (rdir / "run_summary.json").write_text(
                json.dumps(
                    {
                        "world_id": wid,
                        "alias": "alpha",
                        "model": "org/alpha",
                        "tier": "L3",
                        "seed": seed,
                        "seed_pool": "validation",
                        "tier_revision": "LDB-v2.0",
                        "world_physics_sha256": f"{wid}_sha",
                        "audit_passed": True,
                        "containment_passed": True,
                        "scores_voided": False,
                        "total_api_cost_usd_client": 1.25,
                        "decision_eval": {
                            "d_quoted": True,
                            "d_recipe_score": d_base + (seed - 3001),
                            "batch_rejection_prob": 0.05,
                        },
                        "prediction_score": {
                            "p_score": 50.0,
                            "outer_p_norm": 45.0,
                        },
                        "containment": {"clean": True},
                    }
                ),
                encoding="utf-8",
            )

    bio_inc, bio_exc = bls.load_run_records(runs_dir, world_id="bioreactor", tier="L3")
    assert len(bio_inc) == 3 and not bio_exc
    assert all(r.world_id == "bioreactor" for r in bio_inc)

    with pytest.raises(ValueError, match="Mixed world_id values"):
        bls.analyze_cohort(runs_dir, tier="L3", bootstrap_reps=100)

    rep_tl = bls.analyze_cohort(runs_dir, world_id="thermal_lattice", tier="L3", bootstrap_reps=100)
    assert rep_tl["metadata"]["world_id"] == "thermal_lattice"
    assert rep_tl["metadata"]["observed_worlds"] == ["thermal_lattice"]
    assert rep_tl["model_summary"]["alpha"]["metrics"]["D_recipe"]["point_estimate"] == pytest.approx(86.0)

