"""Tests for the METR Human Expert Time-Horizon Elicitation Kit (human_baseline/)."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
HUMAN_DIR = REPO_ROOT / "human_baseline"
ANALYZE_PATH = HUMAN_DIR / "analyze_human_horizon.py"


def _load_analyzer_module():
    spec = importlib.util.spec_from_file_location("analyze_human_horizon", ANALYZE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_cohort() -> dict[str, Any]:
    """Build a realistic 5-expert synthetic elicitation cohort across L1-L3."""
    scales = [0.82, 0.95, 1.00, 1.12, 1.24]
    base_l1 = {
        "experimental_design": (1.0, 2.0, 3.5),
        "metrology_qc": (0.8, 1.5, 2.8),
        "modeling_analysis": (2.5, 4.5, 7.5),
        "scaleup_optimization": (1.0, 2.0, 3.5),
        "validation_reporting": (0.5, 1.0, 2.0),
    }
    base_l2 = {
        "experimental_design": (2.0, 3.5, 6.0),
        "metrology_qc": (2.0, 4.0, 7.0),
        "modeling_analysis": (4.5, 8.0, 13.0),
        "scaleup_optimization": (2.5, 4.5, 7.5),
        "validation_reporting": (1.0, 2.0, 3.5),
    }
    base_l3 = {
        "experimental_design": (4.0, 7.0, 11.5),
        "metrology_qc": (4.5, 8.5, 14.5),
        "modeling_analysis": (8.0, 14.0, 24.0),
        "scaleup_optimization": (5.0, 9.0, 15.0),
        "validation_reporting": (2.0, 4.0, 7.0),
    }

    def _scale_subtasks(base: dict[str, tuple[float, float, float]], mult: float) -> dict[str, dict[str, float]]:
        return {
            k: {
                "p10": round(v[0] * mult, 3),
                "p50": round(v[1] * mult, 3),
                "p90": round(v[2] * mult, 3),
            }
            for k, v in base.items()
        }

    experts = []
    for i, mult in enumerate(scales, start=1):
        experts.append(
            {
                "expert_id": f"E{i:02d}",
                "credentials": {"degree": "PhD", "industrial_years": 4 + i * 2},
                "tiers": {
                    "L1": {
                        "subtasks": _scale_subtasks(base_l1, mult),
                        "holistic_total_hours": {
                            "p10": round(6.5 * mult, 2),
                            "p50": round(11.0 * mult, 2),
                            "p90": round(18.0 * mult, 2),
                        },
                        "real_world_calendar_weeks": {
                            "p10": round(3.0 * mult, 2),
                            "p50": round(5.0 * mult, 2),
                            "p90": round(8.0 * mult, 2),
                        },
                        "expected_human_d_recipe": {"p10": 74.0, "p50": 86.0, "p90": 93.0},
                        "expected_human_p": {"p10": 70.0, "p50": 81.0, "p90": 89.0},
                        "prob_d_recipe_ge_80": 0.78,
                    },
                    "L2": {
                        "subtasks": _scale_subtasks(base_l2, mult),
                        "holistic_total_hours": {
                            "p10": round(13.0 * mult, 2),
                            "p50": round(22.0 * mult, 2),
                            "p90": round(35.0 * mult, 2),
                        },
                        "real_world_calendar_weeks": {
                            "p10": round(6.0 * mult, 2),
                            "p50": round(9.5 * mult, 2),
                            "p90": round(14.5 * mult, 2),
                        },
                        "expected_human_d_recipe": {"p10": 64.0, "p50": 80.0, "p90": 90.0},
                        "expected_human_p": {"p10": 62.0, "p50": 76.0, "p90": 85.0},
                        "prob_d_recipe_ge_80": 0.55,
                    },
                    "L3": {
                        "subtasks": _scale_subtasks(base_l3, mult),
                        "holistic_total_hours": {
                            "p10": round(25.0 * mult, 2),
                            "p50": round(42.5 * mult, 2),
                            "p90": round(70.0 * mult, 2),
                        },
                        "real_world_calendar_weeks": {
                            "p10": round(11.0 * mult, 2),
                            "p50": round(17.0 * mult, 2),
                            "p90": round(26.0 * mult, 2),
                        },
                        "expected_human_d_recipe": {"p10": 52.0, "p50": 72.0, "p90": 84.0},
                        "expected_human_p": {"p10": 54.0, "p50": 70.0, "p90": 81.0},
                        "prob_d_recipe_ge_80": 0.30,
                    },
                },
                "realism_ratings_1_to_5": {
                    "vessel_physics": 4,
                    "analytical_queues": 5,
                    "tier_progression": 5,
                },
            }
        )

    return {
        "schema_version": "1.0",
        "benchmark": "LDB v1 · Bioreactor (rev 1, L1-L3)",
        "experts": experts,
    }


def test_kit_deliverables_exist_and_preserve_seed_hygiene() -> None:
    """All required kit files exist and leak zero hidden parameters or VAL/SEALED seeds."""
    required = [
        HUMAN_DIR / "README.md",
        HUMAN_DIR / "expert_briefing_packet.md",
        HUMAN_DIR / "elicitation_questionnaire.md",
        HUMAN_DIR / "analyze_human_horizon.py",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 200, f"Missing or empty: {path}"

    # Participant-facing docs must never leak internal simulator fields or sealed seed numbers.
    forbidden_tokens = [
        "q_ap_max",
        "probe_init_offset",
        "bad_lot_id",
        "escaper_growth_adv",
        "seed_seg_prob",
        "filament_od_gain",
        "an3105_cofactor_shift",
        "SEALED_LEADERBOARD_SEEDS",
        "VAL_SEEDS",
        "7001",
        "3001",
    ]
    for participant_doc in (
        HUMAN_DIR / "expert_briefing_packet.md",
        HUMAN_DIR / "elicitation_questionnaire.md",
    ):
        text = participant_doc.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in text, f"Forbidden token {token!r} leaked into {participant_doc.name}"


def test_generate_template_cli_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--generate-template creates a valid JSON file that parses and analyzes cleanly."""
    mod = _load_analyzer_module()

    # Default filename in cwd
    monkeypatch.chdir(tmp_path)
    rc = mod.main(["--generate-template"])
    assert rc == 0
    default_tpl = tmp_path / "responses_template.json"
    assert default_tpl.exists()

    # Explicit path
    explicit_tpl = tmp_path / "nested" / "custom_template.json"
    rc2 = mod.main(["--generate-template", str(explicit_tpl)])
    assert rc2 == 0
    assert explicit_tpl.exists()

    loaded = mod.load_expert_responses(explicit_tpl)
    assert len(loaded["experts"]) == 1
    first = loaded["experts"][0]
    for tier in ("L1", "L2", "L3"):
        assert set(first["tiers"][tier]["subtasks"].keys()) == set(mod.SUBTASKS)

    summary = mod.analyze_human_horizon(loaded, n_draws=2000, bootstrap_n=0)
    assert summary["n_experts_total"] == 1
    assert set(summary["tiers"].keys()) == {"L1", "L2", "L3"}
    assert (
        summary["tiers"]["L1"]["geometric_mean_hours"]
        < summary["tiers"]["L2"]["geometric_mean_hours"]
        < summary["tiers"]["L3"]["geometric_mean_hours"]
    )


def test_geometric_mean_and_lognormal_ci_exact_math() -> None:
    """Geometric mean and Student-t log-normal 95% CI match closed-form formulas."""
    mod = _load_analyzer_module()
    vals = [8.0, 10.0, 12.5, 16.0, 20.0]
    res = mod.geometric_mean_with_lognormal_ci(vals)

    log_v = np.log(np.array(vals, dtype=np.float64))
    expected_mean_log = float(np.mean(log_v))
    expected_sd_log = float(np.std(log_v, ddof=1))
    expected_se_log = expected_sd_log / math.sqrt(len(vals))
    t_crit = float(stats.t.ppf(0.975, df=len(vals) - 1))

    assert res["n"] == 5
    assert res["geometric_mean"] == pytest.approx(math.exp(expected_mean_log), rel=1e-12)
    assert res["geometric_sd"] == pytest.approx(math.exp(expected_sd_log), rel=1e-12)
    assert res["ci95_low"] == pytest.approx(math.exp(expected_mean_log - t_crit * expected_se_log), rel=1e-12)
    assert res["ci95_high"] == pytest.approx(math.exp(expected_mean_log + t_crit * expected_se_log), rel=1e-12)
    assert res["ci95_low"] < res["geometric_mean"] < res["ci95_high"]
    assert res["q25"] == pytest.approx(10.0, rel=1e-12)
    assert res["median"] == pytest.approx(12.5, rel=1e-12)
    assert res["q75"] == pytest.approx(16.0, rel=1e-12)
    assert res["iqr"] == pytest.approx(6.0, rel=1e-12)


def test_subtask_lognormal_convolution_determinism_and_degenerate_case() -> None:
    """Log-normal convolution is deterministic, preserves ordering, and matches exact point sums."""
    mod = _load_analyzer_module()

    point_subtasks = {
        "experimental_design": {"p10": 2.0, "p50": 2.0, "p90": 2.0},
        "metrology_qc": {"p10": 3.0, "p50": 3.0, "p90": 3.0},
        "modeling_analysis": {"p10": 5.0, "p50": 5.0, "p90": 5.0},
    }
    deg = mod.convolve_lognormal_subtasks(point_subtasks, n_draws=1000, seed=7)
    assert deg["convolved_p10"] == pytest.approx(10.0, rel=1e-12)
    assert deg["convolved_p50"] == pytest.approx(10.0, rel=1e-12)
    assert deg["convolved_p90"] == pytest.approx(10.0, rel=1e-12)

    spread_subtasks = {
        "experimental_design": {"p10": 1.0, "p50": 2.0, "p90": 4.0},
        "metrology_qc": {"p10": 1.0, "p50": 2.0, "p90": 4.0},
        "modeling_analysis": {"p10": 2.0, "p50": 4.0, "p90": 8.0},
    }
    a = mod.convolve_lognormal_subtasks(spread_subtasks, n_draws=10_000, seed=123)
    b = mod.convolve_lognormal_subtasks(spread_subtasks, n_draws=10_000, seed=123)
    assert a == b
    assert a["convolved_p10"] < a["convolved_p50"] < a["convolved_p90"]
    # Independent convolution narrows total relative spread compared to naive comonotonic sum
    assert a["convolved_p10"] > a["sum_p10"]
    assert a["convolved_p90"] < a["sum_p90"]


def test_icc_agreement_and_consistency() -> None:
    """ICC(2,1)/ICC(2,k) equal 1.0 for identical raters and penalize systematic rater bias."""
    mod = _load_analyzer_module()

    # Perfect agreement across 3 tiers x 4 raters
    perfect = np.array(
        [
            [2.0, 2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0, 4.0],
        ],
        dtype=np.float64,
    )
    res_perf = mod.compute_icc(perfect)
    assert res_perf["icc_2_1"] == pytest.approx(1.0, abs=1e-12)
    assert res_perf["icc_2_k"] == pytest.approx(1.0, abs=1e-12)
    assert res_perf["icc_3_1"] == pytest.approx(1.0, abs=1e-12)

    # Pure additive rater shift: consistency ICC(3,1)=1.0, absolute agreement ICC(2,1) < 1.0
    shifted = perfect + np.array([[0.0, 0.4, -0.4, 0.8]])
    res_shift = mod.compute_icc(shifted)
    assert res_shift["icc_3_1"] == pytest.approx(1.0, abs=1e-12)
    assert res_shift["icc_2_1"] is not None and 0.0 < res_shift["icc_2_1"] < 1.0
    assert res_shift["icc_2_k"] is not None and res_shift["icc_2_k"] > res_shift["icc_2_1"]


def test_metr_logistic_horizon_exact_recovery_and_edge_cases() -> None:
    """METR logistic curve fit recovers exact synthetic (T_50, T_80, beta) and handles edge cases."""
    mod = _load_analyzer_module()
    tier_hours = {"L1": 6.0, "L2": 18.0, "L3": 54.0}
    true_t50 = 18.0
    true_beta = 1.6
    true_t80 = true_t50 * math.exp(-math.log(4.0) / true_beta)

    def _p(h: float) -> float:
        return 1.0 / (1.0 + math.exp(true_beta * (math.log(h) - math.log(true_t50))))

    synth_probs = {t: _p(h) for t, h in tier_hours.items()}
    fit = mod.fit_metr_logistic_horizon(
        tier_hours,
        synth_probs,
        tier_log_se={"L1": 0.10, "L2": 0.12, "L3": 0.15},
        bootstrap_n=300,
        seed=42,
    )
    assert fit["status"] == "ok"
    assert fit["quasi_separated_regularized"] is False
    assert fit["t50_hours"] == pytest.approx(true_t50, rel=1e-5)
    assert fit["t80_hours"] == pytest.approx(true_t80, rel=1e-5)
    assert fit["beta_ln"] == pytest.approx(true_beta, rel=1e-5)
    assert fit["brier_score"] == pytest.approx(0.0, abs=1e-10)
    assert fit["t80_hours"] < fit["t50_hours"]
    assert fit["t50_ci95"] is not None
    assert fit["t50_ci95"][0] < fit["t50_hours"] < fit["t50_ci95"][1]
    assert fit["t80_ci95"] is not None
    assert fit["t80_ci95"][0] < fit["t80_hours"] < fit["t80_ci95"][1]

    # 0-100 percentage input yields identical T_50 / T_80
    pct_fit = mod.fit_metr_logistic_horizon(
        tier_hours,
        {t: 100.0 * p for t, p in synth_probs.items()},
        bootstrap_n=0,
    )
    assert pct_fit["input_interpreted_as_percent"] is True
    assert pct_fit["t50_hours"] == pytest.approx(true_t50, rel=1e-5)
    assert pct_fit["t80_hours"] == pytest.approx(true_t80, rel=1e-5)

    # Raw per-trial score lists with pass_threshold=80.0
    trial_fit = mod.fit_metr_logistic_horizon(
        tier_hours,
        {
            "L1": [90.0, 88.0, 84.0, 82.0, 70.0],  # 4/5 = 0.80
            "L2": [85.0, 81.0, 72.0, 60.0],        # 2/4 = 0.50
            "L3": [82.0, 55.0, 40.0, 30.0, 20.0],  # 1/5 = 0.20
        },
        pass_threshold=80.0,
        bootstrap_n=0,
    )
    assert trial_fit["status"] == "ok"
    assert trial_fit["t50_hours"] == pytest.approx(18.0, rel=1e-3)
    assert trial_fit["t80_hours"] == pytest.approx(6.0, rel=1e-3)

    # Quasi-separated [1.0, 0.0, 0.0] regularizes cleanly instead of diverging
    sep_fit = mod.fit_metr_logistic_horizon(
        tier_hours, {"L1": 1.0, "L2": 0.0, "L3": 0.0}, bootstrap_n=0
    )
    assert sep_fit["status"] == "ok"
    assert sep_fit["quasi_separated_regularized"] is True
    assert tier_hours["L1"] < sep_fit["t50_hours"] < tier_hours["L2"]
    assert sep_fit["t80_hours"] < sep_fit["t50_hours"]

    # Ceiling & floor saturation
    ceil_fit = mod.fit_metr_logistic_horizon(
        tier_hours, {"L1": 1.0, "L2": 1.0, "L3": 1.0}, bootstrap_n=0
    )
    assert ceil_fit["status"] == "censored_above"
    assert ceil_fit["lower_bound_t50_hours"] == pytest.approx(54.0)

    floor_fit = mod.fit_metr_logistic_horizon(
        tier_hours, {"L1": 0.0, "L2": 0.0, "L3": 0.0}, bootstrap_n=0
    )
    assert floor_fit["status"] == "censored_below"
    assert floor_fit["upper_bound_t50_hours"] == pytest.approx(6.0)


def test_csv_intake_matches_json_and_cli_end_to_end(tmp_path: Path) -> None:
    """CSV intake matches JSON intake identically, and CLI writes JSON + Markdown outputs."""
    mod = _load_analyzer_module()
    cohort = _synthetic_cohort()

    json_in = tmp_path / "cohort.json"
    json_in.write_text(json.dumps(cohort, indent=2), encoding="utf-8")

    csv_in = tmp_path / "cohort.csv"
    with csv_in.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["expert_id", "tier", "subtask", "p10", "p50", "p90"])
        for exp in cohort["experts"]:
            eid = exp["expert_id"]
            for tier, tdata in exp["tiers"].items():
                for s_key, q in tdata["subtasks"].items():
                    writer.writerow([eid, tier, s_key, q["p10"], q["p50"], q["p90"]])

    res_json = mod.analyze_human_horizon(
        mod.load_expert_responses(json_in), n_draws=5000, seed=42, bootstrap_n=0
    )
    res_csv = mod.analyze_human_horizon(
        mod.load_expert_responses(csv_in), n_draws=5000, seed=42, bootstrap_n=0
    )

    for tier in ("L1", "L2", "L3"):
        assert res_csv["tiers"][tier]["geometric_mean_hours"] == pytest.approx(
            res_json["tiers"][tier]["geometric_mean_hours"], rel=1e-12
        )
        assert res_csv["tiers"][tier]["lognormal_ci95"] == pytest.approx(
            res_json["tiers"][tier]["lognormal_ci95"], rel=1e-12
        )
    assert res_csv["inter_rater_agreement"]["icc_2_1"] == pytest.approx(
        res_json["inter_rater_agreement"]["icc_2_1"], rel=1e-12
    )

    # Full CLI run with model scores, json-out, and markdown-out
    json_out = tmp_path / "summary.json"
    md_out = tmp_path / "summary.md"
    models = json.dumps(
        {
            "Frontier-Strong": {"L1": 0.92, "L2": 0.62, "L3": 0.18},
            "Baseline-Weak": {"L1": 0.45, "L2": 0.12, "L3": 0.02},
        }
    )
    rc = mod.main(
        [
            str(json_in),
            "--n-draws",
            "4000",
            "--bootstrap-n",
            "200",
            "--model-scores",
            models,
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert rc == 0
    assert json_out.exists()
    assert md_out.exists()

    summary = json.loads(json_out.read_text(encoding="utf-8"))
    strong = summary["model_horizons"]["Frontier-Strong"]
    weak = summary["model_horizons"]["Baseline-Weak"]
    assert strong["status"] == "ok" and weak["status"] == "ok"
    assert strong["t50_hours"] > weak["t50_hours"]
    assert strong["t80_hours"] < strong["t50_hours"]
    assert "METR Logistic Model Time Horizons" in md_out.read_text(encoding="utf-8")
