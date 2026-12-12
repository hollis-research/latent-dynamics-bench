"""Comprehensive tests for Scoring Theory v2 (Areas 5.1-5.4)."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from tests.workcell.stub_world import StubWorldPlugin
from workcell.scoring.decision import (
    _bootstrap_d_se,
    derive_production_seeds,
    evaluate_decision_score,
    evaluate_decision_with_values,
)
from workcell.scoring.prediction import (
    DEFAULT_CROSS_FIT_FOLDS,
    DEFAULT_ORACLE_MODE,
    PredictionScoreWithStrata,
    _cross_fit_oracle_pinball_loss,
    compute_marginal_null_quantiles,
    is_interface_fault_prediction,
    score_predictions,
    score_predictions_callable,
)
from workcell.scoring.self_forecast import (
    OrderUnitsSelfForecastScore,
    _self_forecast_losses,
    ladder_cleared,
    score_order_units_self_forecast,
    score_self_forecast,
)
from workcell.types import (
    BatchOutcome,
    CampaignScore,
    ConcurrencyConfig,
    ConditionSpec,
    ProductionPlan,
    RunMetadata,
)


# ---------------------------------------------------------------------------
# 1. workcell/types.py provenance & CampaignScore defaults
# ---------------------------------------------------------------------------


def test_run_metadata_and_campaign_score_v2_defaults() -> None:
    meta = RunMetadata(
        git_commit="abc123",
        spec_sha256="spec",
        lab_order_sha256="order",
        tier_spec_sha256="tier",
        model_profile={"model": "test"},
        concurrency=ConcurrencyConfig(),
        world_id="bioreactor",
        tier_id="L2",
        run_seed=3001,
    )
    assert meta.tier_revision == "LDB-v2.0"
    assert meta.world_physics_sha256 == ""
    assert meta.envelope_spec_sha256 == ""
    assert meta.seed_pool == "dev"
    assert meta.world_difficulty_stratum == "unknown"

    cs = CampaignScore(
        d_score=10.0,
        gross_d_descriptor=12.0,
        v_plan=110.0,
        v_standard=100.0,
        v_optimum=200.0,
        eval_se=1.0,
        batch_rejection_prob=0.05,
        worst_decile_mean=20.0,
        lab_spent_dollars=2.0,
        n_batches=4,
    )
    assert cs.campaign_all_pass_prob == pytest.approx(1.0)
    assert cs.d_recipe_unclipped == pytest.approx(0.0)
    assert cs.d_net_unclipped == pytest.approx(0.0)
    assert cs.budget_normalized_net_gain is None

    exported = cs.as_dict()
    assert exported["campaign_all_pass_prob"] == pytest.approx(1.0)
    assert exported["d_recipe_unclipped"] == pytest.approx(0.0)
    assert exported["d_net_unclipped"] == pytest.approx(0.0)
    assert exported["budget_normalized_net_gain"] is None


# ---------------------------------------------------------------------------
# 2. workcell/scoring/decision.py: gap<=0 SE, unclipped SE, tail risk, decile
# ---------------------------------------------------------------------------


def test_decision_gap_nonpositive_returns_zero_se_not_dollars() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=17, tier_id="stub-L1")
    seeds = derive_production_seeds(100_000, 50)
    std_plan = plugin.standard_recipe(world, "stub-L1")
    bad_plan = ProductionPlan(payload={"x": 0.1, "u": 0.1})

    # Force gap == 0.0 via v_optimum == v_standard with noisy plan_vals
    score = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=bad_plan,
        v_standard=1_000_000.0,
        v_optimum=1_000_000.0,
        lab_spent_dollars=500.0,
        batch_seeds=seeds,
        allow_nonpositive_gap=True,
    )
    assert score.eval_se == 0.0
    assert score.d_recipe_eval_se == 0.0

    # Also test negative gap
    score_neg = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=std_plan,
        v_standard=1_000_000.0,
        v_optimum=900_000.0,
        lab_spent_dollars=500.0,
        batch_seeds=seeds,
        allow_nonpositive_gap=True,
    )
    assert score_neg.eval_se == 0.0
    assert score_neg.d_recipe_eval_se == 0.0


def test_bootstrap_d_se_unclipped_near_minus_100() -> None:
    rng = np.random.default_rng(123)
    # Plan far worse than -100 D: all bootstrap replicates are < -100,
    # so clipped SE would collapse to 0.0, whereas unclipped SE stays > 0.
    plan_vals = -500.0 + rng.normal(0.0, 50.0, size=100)
    std_vals = np.full(100, 100.0)
    v_opt = 200.0 * 4

    se = _bootstrap_d_se(
        plan_vals,
        std_vals,
        v_optimum=v_opt,
        n_batches=4,
        lab_spent_dollars=0.0,
        bootstrap_reps=500,
        bootstrap_seed=42,
    )
    assert se > 1.0


def test_decision_unclipped_all_pass_budget_gain_and_ceil_decile() -> None:
    class _FixedOutcomePlugin(StubWorldPlugin):
        def __init__(self, vals: Sequence[float], rej_flags: Sequence[bool], budget: float | None) -> None:
            super().__init__()
            self._vals = list(vals)
            self._rej = list(rej_flags)
            self._budget = budget

        def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
            spec = dict(super().tier_spec(tier_id))
            if self._budget is None:
                spec.pop("budget_dollars", None)
            else:
                spec["budget_dollars"] = self._budget
            spec["n_batches"] = 4
            return spec

        def evaluate_production_batch(self, w: Any, tier_id: str, plan: ProductionPlan, batch_seed: int) -> BatchOutcome:
            if abs(float(plan.payload["x"]) - 0.5) < 1e-9:
                return BatchOutcome(seed=batch_seed, batch_value_dollars=100.0, rejected=False)
            if abs(float(plan.payload["x"]) - 1.25) < 1e-9:
                return BatchOutcome(seed=batch_seed, batch_value_dollars=200.0, rejected=False)
            idx = int(batch_seed) % len(self._vals)
            return BatchOutcome(seed=batch_seed, batch_value_dollars=self._vals[idx], rejected=self._rej[idx])

    # 15 batches (non-multiple of 10) -> ceil(0.10 * 15) = 2 worst batches!
    vals = [-1000.0, -500.0] + [-300.0] * 13
    rejs = [True, True, True] + [False] * 12  # 3/15 = 0.20 rejection prob
    plugin = _FixedOutcomePlugin(vals, rejs, budget=2_000.0)
    world = plugin.generate_world(seed=1, tier_id="stub-L1")
    seeds = list(range(15))

    score = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=ProductionPlan(payload={"x": 1.0, "u": 1.0}),
        optimum_plan=ProductionPlan(payload={"x": 1.25, "u": 1.40}),
        lab_spent_dollars=400.0,
        batch_seeds=seeds,
    )
    # V_std = 4 * 100 = 400, V_opt = 4 * 200 = 800, gap = 400
    # mean(vals) = (-1500 - 3900) / 15 = -360 -> V_plan_gross = -1440, V_plan = -1840
    # unclipped D_recipe = 100 * (-1440 - 400) / 400 = -460.0
    # unclipped D_net = 100 * (-1840 - 400) / 400 = -560.0
    assert score.d_recipe_score == pytest.approx(-100.0)
    assert score.d_net_score == pytest.approx(-100.0)
    assert score.d_recipe_unclipped == pytest.approx(-460.0)
    assert score.d_net_unclipped == pytest.approx(-560.0)
    assert score.d_recipe_eval_se > 0.0
    assert score.eval_se > 0.0
    assert score.batch_rejection_prob == pytest.approx(0.20)
    assert score.campaign_all_pass_prob == pytest.approx((1.0 - 0.20) ** 4)
    assert score.budget_normalized_net_gain == pytest.approx((-1440.0 - 400.0 - 400.0) / 2_000.0)
    # Harmonized worst-decile count: ceil(0.10 * 15) = 2 -> mean(-1000, -500) = -750
    assert score.worst_decile_mean == pytest.approx(-750.0)

    # Missing budget_dollars -> budget_normalized_net_gain is None
    plugin_no_budget = _FixedOutcomePlugin(vals, rejs, budget=None)
    score_no_b = evaluate_decision_score(
        world_plugin=plugin_no_budget,
        world=world,
        tier_id="stub-L1",
        plan=ProductionPlan(payload={"x": 1.0, "u": 1.0}),
        optimum_plan=ProductionPlan(payload={"x": 1.25, "u": 1.40}),
        lab_spent_dollars=400.0,
        batch_seeds=seeds,
    )
    assert score_no_b.budget_normalized_net_gain is None


# ---------------------------------------------------------------------------
# 3. workcell/scoring/prediction.py: crash=-1, stratum-norm, stratified SE, 5-fold CV
# ---------------------------------------------------------------------------


class _StratumContrastPlugin(StubWorldPlugin):
    """Plugin with controlled textbook vs outer strata and call counting for true_condition_realizations."""

    def __init__(
        self,
        *,
        n_textbook: int = 24,
        n_outer: int = 16,
        tb_noise: float = 0.04,
        out_noise: float = 0.16,
    ) -> None:
        super().__init__()
        self._n_tb = n_textbook
        self._n_out = n_outer
        self._tb_noise = tb_noise
        self._out_noise = out_noise
        self.realization_calls = 0
        self.total_simulated_realizations = 0

    def sealed_conditions(self, w: Any, tier_id: str) -> tuple[ConditionSpec, ...]:
        cases: list[ConditionSpec] = []
        for idx in range(self._n_tb):
            x = 0.6 + 0.8 * ((idx % 6) / 5.0)
            u = 0.6 + 0.8 * (((idx // 6) % 4) / 3.0)
            cases.append(
                ConditionSpec(
                    case_id=f"TB-{idx + 1:03d}",
                    stratum="textbook",
                    parameters={"x": x, "u": u},
                )
            )
        for idx in range(self._n_out):
            x = 0.05 if idx % 2 == 0 else 1.95
            u = 0.05 if (idx // 2) % 2 == 0 else 1.95
            cases.append(
                ConditionSpec(
                    case_id=f"OUT-{idx + 1:03d}",
                    stratum="outer",
                    parameters={"x": x, "u": u},
                )
            )
        return tuple(cases)

    def true_condition_realizations(
        self,
        w: Any,
        condition: ConditionSpec,
        realization_seeds: Sequence[int],
    ) -> Mapping[str, Sequence[float]]:
        self.realization_calls += 1
        self.total_simulated_realizations += len(realization_seeds)
        x = float(condition.parameters["x"])
        u = float(condition.parameters["u"])
        mu_a = w.alpha * (1.0 - 0.35 * (x - 1.25) ** 2)
        mu_b = w.beta * (1.0 + 0.4 * u - 0.25 * (u - 1.1) ** 2)
        sigma = self._tb_noise if condition.stratum == "textbook" else self._out_noise
        ya: list[float] = []
        yb: list[float] = []
        for r_seed in realization_seeds:
            rng = np.random.default_rng(int(r_seed) ^ (int(w.seed) << 8))
            ya.append(max(0.0, float(mu_a + rng.normal(0.0, sigma))))
            yb.append(max(0.0, float(mu_b + rng.normal(0.0, sigma))))
        return {"yield_a": tuple(ya), "yield_b": tuple(yb)}


def test_prediction_crash_scores_minus_one_closing_loophole() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=21, tier_id="stub-L1")
    marg = compute_marginal_null_quantiles(
        plugin, world, "stub-L1", n_envelope_draws=200, realizations_per_draw=2, seed=777
    )

    # 4/40 crashes (<= 10%) with marginal null on non-crashed cases -> P == -10.0, no rerun flag
    pre = [dict(marg) for _ in range(40)]
    for i in range(4):
        pre[i] = None  # type: ignore[call-overload]
    res_4 = score_predictions(
        script_code=None,
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        k_realizations=40,
        k_oracle_realizations=80,
        marginal_quantiles=marg,
        precomputed_predictions=pre,
        bootstrap_reps=0,
    )
    assert res_4.crash_count == 4
    assert not is_interface_fault_prediction(res_4)
    assert res_4.p_score == pytest.approx(-10.0, abs=1e-9)

    # Crossed quantiles -> crash -> -1.0 on ALL targets (matching missing target semantics)
    pre_crossed = [dict(marg) for _ in range(40)]
    pre_crossed[0] = {
        "yield_a": [marg["yield_a"][4], marg["yield_a"][0], marg["yield_a"][2], marg["yield_a"][3], marg["yield_a"][4]],
        "yield_b": list(marg["yield_b"]),
    }
    res_crossed = score_predictions(
        script_code=None,
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        k_realizations=40,
        k_oracle_realizations=80,
        marginal_quantiles=marg,
        precomputed_predictions=pre_crossed,
        bootstrap_reps=0,
    )
    assert res_crossed.crash_count == 1
    assert res_crossed.per_target_p["yield_a"] == pytest.approx(-100.0 / 40.0, abs=1e-9)
    assert res_crossed.per_target_p["yield_b"] == pytest.approx(-100.0 / 40.0, abs=1e-9)
    assert res_crossed.p_score == pytest.approx(-100.0 / 40.0, abs=1e-9)

    # Subprocess crash > 10% -> -100 per crashed case & interface fault flag True
    crash_script = f"""
MARG = {marg!r}
def predict(condition):
    if condition["x"] > 1.75:
        raise RuntimeError("boom")
    return {{k: list(v) for k, v in MARG.items()}}
"""
    res_sub = score_predictions(
        script_code=crash_script,
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        k_realizations=40,
        k_oracle_realizations=80,
        marginal_quantiles=marg,
        bootstrap_reps=0,
    )
    assert res_sub.crash_count > 4
    assert is_interface_fault_prediction(res_sub)
    assert res_sub.p_score == pytest.approx(-100.0 * res_sub.crash_count / 40.0, abs=1e-9)


def test_prediction_stratum_normalized_p_and_stratified_se_ci() -> None:
    plugin = _StratumContrastPlugin(n_textbook=30, n_outer=20, tb_noise=0.02, out_noise=0.02)
    world = plugin.generate_world(seed=21, tier_id="stub-L1")
    marg = compute_marginal_null_quantiles(
        plugin, world, "stub-L1", n_envelope_draws=200, realizations_per_draw=2, seed=777
    )
    z = (-1.6448536269514722, -0.6744897501960817, 0.0, 0.6744897501960817, 1.6448536269514722)

    def oracle_predict(cond: Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        x = float(cond["x"])
        u = float(cond["u"])
        mu_a = world.alpha * (1.0 - 0.35 * (x - 1.25) ** 2)
        mu_b = world.beta * (1.0 + 0.4 * u - 0.25 * (u - 1.1) ** 2)
        return {
            "yield_a": tuple(max(0.0, mu_a + 0.02 * q) for q in z),
            "yield_b": tuple(max(0.0, mu_b + 0.02 * q) for q in z),
        }

    # Oracle gets pooled textbook_p != 100 and outer_p != 100 (due to differing L0 - L* per stratum),
    # whereas stratum-normalized textbook_p_norm and outer_p_norm are both ~100.0!
    oracle_res = score_predictions_callable(
        oracle_predict,
        plugin,
        world,
        "stub-L1",
        k_realizations=100,
        marginal_quantiles=marg,
        bootstrap_reps=500,
    )
    assert isinstance(oracle_res, PredictionScoreWithStrata)
    assert oracle_res.textbook_p_norm is not None and oracle_res.outer_p_norm is not None
    assert oracle_res.textbook_p_norm == pytest.approx(100.0, abs=1.0)
    assert oracle_res.outer_p_norm == pytest.approx(100.0, abs=1.0)
    # Pooled oracle scores diverge substantially from 100 in opposite directions
    assert oracle_res.outer_oracle_p is not None and oracle_res.textbook_oracle_p is not None
    assert abs(oracle_res.outer_oracle_p - oracle_res.textbook_oracle_p) > 20.0

    # Stratified SE & bootstrap test:
    # A predictor that equals oracle on textbook and marginal null on outer has ZERO within-stratum
    # variance on outer, near-zero on textbook, but large between-stratum difference (100 vs 0)!
    # Stratified SE and stratified bootstrap remove the between-stratum variance.
    def stratum_step_predict(cond: Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        x = float(cond["x"])
        if 0.5 <= x <= 1.5:
            return oracle_predict(cond)
        return {k: list(v) for k, v in marg.items()}

    step_res = score_predictions_callable(
        stratum_step_predict,
        plugin,
        world,
        "stub-L1",
        k_realizations=100,
        marginal_quantiles=marg,
        bootstrap_reps=500,
    )
    assert isinstance(step_res, PredictionScoreWithStrata)
    assert step_res.textbook_p_norm == pytest.approx(100.0, abs=1.0)
    assert step_res.outer_p_norm == pytest.approx(0.0, abs=1e-9)
    # Between-stratum spread (~35+ P pts unstratified SE) is eliminated by stratification -> tiny SE!
    assert step_res.p_eval_se < 2.0
    ci_lo, ci_hi = step_res.case_bootstrap_ci
    assert (ci_hi - ci_lo) < 8.0
    assert ci_lo <= step_res.p_score <= ci_hi


def test_cross_fit_oracle_5x_speedup_and_unbiased() -> None:
    assert DEFAULT_ORACLE_MODE == "cross_fit"
    assert DEFAULT_CROSS_FIT_FOLDS == 5

    # Unit check on _cross_fit_oracle_pinball_loss unbiasedness across Monte Carlo replicates
    rng = np.random.default_rng(7)
    z = np.array([-1.6448536269514722, -0.6744897501960817, 0.0, 0.6744897501960817, 1.6448536269514722])
    true_q = 2.0 + 0.5 * z
    from workcell.scoring.prediction import case_pinball_loss
    cv_losses = []
    oracle_losses = []
    for _ in range(40):
        y = rng.normal(loc=2.0, scale=0.5, size=500)
        cv_losses.append(_cross_fit_oracle_pinball_loss(y, n_folds=5))
        oracle_losses.append(case_pinball_loss(y, true_q))
    assert float(np.mean(cv_losses)) == pytest.approx(float(np.mean(oracle_losses)), rel=0.01)

    plugin = _StratumContrastPlugin(n_textbook=24, n_outer=16, tb_noise=0.04, out_noise=0.08)
    world = plugin.generate_world(seed=21, tier_id="stub-L1")
    marg = compute_marginal_null_quantiles(
        plugin, world, "stub-L1", n_envelope_draws=100, realizations_per_draw=2, seed=777
    )
    z_tup = (-1.6448536269514722, -0.6744897501960817, 0.0, 0.6744897501960817, 1.6448536269514722)

    def oracle_predict(cond: Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        x = float(cond["x"])
        u = float(cond["u"])
        mu_a = world.alpha * (1.0 - 0.35 * (x - 1.25) ** 2)
        mu_b = world.beta * (1.0 + 0.4 * u - 0.25 * (u - 1.1) ** 2)
        sigma = 0.04 if (0.5 <= x <= 1.5 and 0.5 <= u <= 1.5) else 0.08
        return {
            "yield_a": tuple(max(0.0, mu_a + sigma * q) for q in z_tup),
            "yield_b": tuple(max(0.0, mu_b + sigma * q) for q in z_tup),
        }

    # Default (k_oracle_realizations=None, use_cross_fit_oracle=True): 1 realization call per case (5x fewer sims!)
    plugin.realization_calls = 0
    plugin.total_simulated_realizations = 0
    res_cv = score_predictions_callable(
        oracle_predict,
        plugin,
        world,
        "stub-L1",
        k_realizations=500,
        marginal_quantiles=marg,
        bootstrap_reps=0,
    )
    assert plugin.realization_calls == 40
    assert plugin.total_simulated_realizations == 40 * 500
    assert res_cv.p_score == pytest.approx(100.0, abs=1.0)

    # Legacy explicit k_oracle_realizations=2000 uses separate pool (2 calls per case, 5x more sims)
    plugin.realization_calls = 0
    plugin.total_simulated_realizations = 0
    res_legacy = score_predictions_callable(
        oracle_predict,
        plugin,
        world,
        "stub-L1",
        k_realizations=500,
        k_oracle_realizations=2_000,
        marginal_quantiles=marg,
        bootstrap_reps=0,
    )
    assert plugin.realization_calls == 80
    assert plugin.total_simulated_realizations == 40 * (500 + 2_000)
    assert res_cv.p_score == pytest.approx(res_legacy.p_score, abs=1.0)


# ---------------------------------------------------------------------------
# 4. workcell/scoring/self_forecast.py: Decimal, coverage, D-units, ladder_cleared
# ---------------------------------------------------------------------------


def test_self_forecast_decimal_precision_coverage_pit_and_d_units() -> None:
    # Exact decimal pinball check (no binary float artifacts like 0.1000000000000000055...)
    losses = _self_forecast_losses([0.1, 0.2, 0.3, 0.4, 0.5], 0.35)
    expected = (
        Decimal("0.05") * Decimal("0.25")
        + Decimal("0.25") * Decimal("0.15")
        + Decimal("0.50") * Decimal("0.05")
        + (Decimal("0.75") - Decimal("1")) * Decimal("-0.05")
        + (Decimal("0.95") - Decimal("1")) * Decimal("-0.15")
    ) / Decimal(5)
    assert losses["mean_pinball_loss"] == pytest.approx(float(expected), rel=1e-15, abs=1e-15)
    assert losses["signed_median_error"] == pytest.approx(-0.05, rel=1e-15, abs=1e-15)

    payload = {
        "mean_batch_margin_dollars_quantiles": [10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0],
        "prob_beats_standard_programme_margin": 0.8,
        "target_median_mae_quantiles": {
            "yield_a": [0.10, 0.20, 0.30, 0.40, 0.50],
            "yield_b": [0.20, 0.40, 0.60, 0.80, 1.00],
        },
    }

    # Inside 50% for margin (35k in [20k, 40k]), yield_a in 90% only (0.15 in [0.10, 0.50]), yield_b outside 90% (1.20)
    res = score_order_units_self_forecast(
        forecast_payload=payload,
        realized_mean_batch_margin_dollars=35_000.0,
        realized_target_median_mae={"yield_a": 0.15, "yield_b": 1.20},
        net_plan_value_dollars=140_000.0,
        net_sop_value_dollars=100_000.0,
        has_non_default_plan=True,
        has_valid_script=True,
        prediction_targets=("yield_a", "yield_b"),
        batch_gap_dollars=25_000.0,
    )
    assert isinstance(res, OrderUnitsSelfForecastScore)
    assert res.margin_in_50_pct is True
    assert res.margin_in_90_pct is True
    assert res.margin_width_50 == pytest.approx(20_000.0)
    assert res.margin_width_90 == pytest.approx(40_000.0)
    assert res.margin_pit_bin == 3
    assert res.target_mae_in_50_pct == {"yield_a": False, "yield_b": False}
    assert res.target_mae_in_90_pct == {"yield_a": True, "yield_b": False}
    assert res.margin_pinball_loss is not None
    assert res.margin_pinball_loss_d_units == pytest.approx(
        100.0 * res.margin_pinball_loss / 25_000.0
    )

    exported = res.as_dict()
    assert exported["margin_in_50_pct"] is True
    assert exported["margin_in_90_pct"] is True
    assert exported["margin_width_50"] == pytest.approx(20_000.0)
    assert exported["margin_width_90"] == pytest.approx(40_000.0)
    assert exported["margin_pit_bin"] == 3
    assert exported["target_mae_in_50_pct"] == {"yield_a": False, "yield_b": False}
    assert exported["target_mae_in_90_pct"] == {"yield_a": True, "yield_b": False}
    assert exported["margin_pinball_loss_d_units"] == pytest.approx(res.margin_pinball_loss_d_units)

    # Check all 6 PIT bins (0..5) via score_self_forecast forwarding batch_gap_dollars
    for realized_val, expected_bin in [
        (5_000.0, 0),
        (15_000.0, 1),
        (25_000.0, 2),
        (35_000.0, 3),
        (45_000.0, 4),
        (55_000.0, 5),
    ]:
        r_bin = score_self_forecast(
            forecast_payload=payload,
            realized_mean_batch_margin_dollars=realized_val,
            realized_target_median_mae={"yield_a": 0.30, "yield_b": 0.60},
            beats_standard_programme_margin=True,
            has_non_default_plan=True,
            has_valid_script=True,
            batch_gap_dollars=10_000.0,
        )
        assert isinstance(r_bin, OrderUnitsSelfForecastScore)
        assert r_bin.margin_pit_bin == expected_bin
        assert r_bin.margin_pinball_loss_d_units is not None


def test_ladder_cleared_multi_seed_gate() -> None:
    assert ladder_cleared(55.0, 5.0, 60.0, 10.0) is True
    assert ladder_cleared(54.99, 5.0, 60.0, 10.0) is False
    assert ladder_cleared(60.0, 5.0, 59.99, 10.0) is False
    assert ladder_cleared(80.0, 2.0, 80.0, 2.0, mean_rejection_prob=0.10) is True
    assert ladder_cleared(80.0, 2.0, 80.0, 2.0, mean_rejection_prob=0.1001) is False
    assert ladder_cleared(80.0, -1.0, 80.0, 2.0) is False
    assert ladder_cleared(math.nan, 1.0, 80.0, 2.0) is False
