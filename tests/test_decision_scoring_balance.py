"""Targeted unit tests for balanced D_recipe vs D_net scoring."""

from __future__ import annotations

import numpy as np
import pytest

from workcell.scoring.decision import (
    _bootstrap_d_se,
    derive_production_seeds,
    evaluate_decision_score,
    evaluate_decision_with_values,
)
from workcell.types import CampaignScore, ProductionPlan

from tests.workcell.stub_world import StubWorldPlugin


def test_campaign_score_backward_compat_and_as_dict() -> None:
    """Existing positional/keyword CampaignScore construction keeps working with safe defaults."""
    baseline = CampaignScore(
        d_score=21.5,
        gross_d_descriptor=29.2,
        v_plan=205_000.0,
        v_standard=130_000.0,
        v_optimum=483_000.0,
        eval_se=0.74,
        batch_rejection_prob=0.02,
        worst_decile_mean=34_600.0,
        lab_spent_dollars=28_000.0,
        n_batches=4,
    )
    assert baseline.d_score == pytest.approx(21.5)
    assert baseline.gross_d_descriptor == pytest.approx(29.2)
    assert baseline.eval_se == pytest.approx(0.74)
    assert baseline.defaulted_to_sop is False
    assert baseline.p_luck is None
    assert baseline.intervention_count is None
    assert baseline.d_recipe_score == pytest.approx(0.0)
    assert baseline.d_recipe_eval_se == pytest.approx(0.0)
    assert baseline.v_plan_gross == pytest.approx(0.0)
    assert baseline.d_net_score == pytest.approx(0.0)
    assert baseline.lab_spend_drag_d == pytest.approx(0.0)
    assert baseline.rd_roi_multiple is None

    exported = baseline.as_dict()
    expected_keys = {
        "d_score",
        "gross_d_descriptor",
        "v_plan",
        "v_standard",
        "v_optimum",
        "eval_se",
        "batch_rejection_prob",
        "worst_decile_mean",
        "lab_spent_dollars",
        "n_batches",
        "defaulted_to_sop",
        "p_luck",
        "intervention_count",
        "d_recipe_score",
        "d_recipe_eval_se",
        "v_plan_gross",
        "d_net_score",
        "lab_spend_drag_d",
        "rd_roi_multiple",
        "campaign_all_pass_prob",
        "d_recipe_unclipped",
        "d_net_unclipped",
        "budget_normalized_net_gain",
    }
    assert set(exported.keys()) == expected_keys
    assert exported["d_score"] == pytest.approx(21.5)
    assert exported["gross_d_descriptor"] == pytest.approx(29.2)
    assert exported["rd_roi_multiple"] is None


def test_decision_balance_fields_non_default_zero_spend_and_sop_default() -> None:
    """Verify exact values across non-default, zero-spend, and SOP-default plans."""
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=17, tier_id="stub-L1")
    seeds = derive_production_seeds(100_000, 200)
    opt_plan = ProductionPlan(payload={"x": 1.25, "u": 1.40})
    mid_plan = ProductionPlan(payload={"x": 1.15, "u": 1.10})
    std_plan = plugin.standard_recipe(world, "stub-L1")

    std_vals = [
        plugin.evaluate_production_batch(world, "stub-L1", std_plan, s).batch_value_dollars
        for s in seeds
    ]

    # 1. Zero-spend non-default plan: D_recipe == D_net == d_score, SEs match, ROI is None
    zero_score, zero_vals = evaluate_decision_with_values(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=mid_plan,
        optimum_plan=opt_plan,
        lab_spent_dollars=0.0,
        batch_seeds=seeds,
        bootstrap_reps=400,
        bootstrap_seed=99,
    )
    expected_v_gross = zero_score.n_batches * float(zero_vals.mean())
    gap = zero_score.v_optimum - zero_score.v_standard
    expected_d_recipe = max(-100.0, 100.0 * (expected_v_gross - zero_score.v_standard) / gap)

    assert zero_score.v_plan_gross == pytest.approx(expected_v_gross, rel=1e-12, abs=1e-12)
    assert zero_score.v_plan == pytest.approx(expected_v_gross, rel=1e-12, abs=1e-12)
    assert zero_score.d_recipe_score == pytest.approx(expected_d_recipe, rel=1e-12, abs=1e-12)
    assert zero_score.gross_d_descriptor == pytest.approx(zero_score.d_recipe_score, rel=1e-12, abs=1e-12)
    assert zero_score.d_net_score == pytest.approx(zero_score.d_score, rel=1e-12, abs=1e-12)
    assert zero_score.d_recipe_score == pytest.approx(zero_score.d_net_score, rel=1e-12, abs=1e-12)
    assert zero_score.d_recipe_eval_se == pytest.approx(zero_score.eval_se, rel=1e-12, abs=1e-12)
    assert zero_score.lab_spend_drag_d == pytest.approx(0.0, abs=1e-12)
    assert zero_score.rd_roi_multiple is None

    # 2. Non-default plan with positive spend
    spent = 1_250.0
    paid_score, paid_vals = evaluate_decision_with_values(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=mid_plan,
        optimum_plan=opt_plan,
        lab_spent_dollars=spent,
        batch_seeds=seeds,
        bootstrap_reps=400,
        bootstrap_seed=99,
    )
    expected_d_net = max(-100.0, 100.0 * (expected_v_gross - spent - paid_score.v_standard) / gap)
    expected_recipe_se = _bootstrap_d_se(
        paid_vals,
        np.asarray(std_vals, dtype=float),
        v_optimum=paid_score.v_optimum,
        n_batches=paid_score.n_batches,
        lab_spent_dollars=0.0,
        bootstrap_reps=400,
        bootstrap_seed=99,
    )
    assert paid_score.v_plan_gross == pytest.approx(expected_v_gross, rel=1e-12, abs=1e-12)
    assert paid_score.v_plan == pytest.approx(expected_v_gross - spent, rel=1e-12, abs=1e-12)
    assert paid_score.d_recipe_score == pytest.approx(expected_d_recipe, rel=1e-12, abs=1e-12)
    assert paid_score.gross_d_descriptor == pytest.approx(paid_score.d_recipe_score, rel=1e-12, abs=1e-12)
    assert paid_score.d_net_score == pytest.approx(expected_d_net, rel=1e-12, abs=1e-12)
    assert paid_score.d_score == pytest.approx(paid_score.d_net_score, rel=1e-12, abs=1e-12)
    assert paid_score.d_recipe_eval_se == pytest.approx(expected_recipe_se, rel=1e-12, abs=1e-12)
    assert paid_score.d_recipe_eval_se == pytest.approx(zero_score.d_recipe_eval_se, rel=1e-12, abs=1e-12)
    assert paid_score.lab_spend_drag_d == pytest.approx(
        paid_score.d_recipe_score - paid_score.d_net_score, rel=1e-12, abs=1e-12
    )
    assert paid_score.lab_spend_drag_d == pytest.approx(100.0 * spent / gap, rel=1e-12, abs=1e-12)
    assert paid_score.rd_roi_multiple == pytest.approx(
        (expected_v_gross - paid_score.v_standard) / spent, rel=1e-12, abs=1e-12
    )

    # 3. SOP-default plans (plan=None and defaulted_to_sop=True)
    for sop_kwargs in (
        {"plan": None, "defaulted_to_sop": False, "lab_spent_dollars": 0.0},
        {"plan": None, "defaulted_to_sop": False, "lab_spent_dollars": 800.0},
        {"plan": mid_plan, "defaulted_to_sop": True, "lab_spent_dollars": 800.0},
    ):
        sop_res = evaluate_decision_score(
            world_plugin=plugin,
            world=world,
            tier_id="stub-L1",
            optimum_plan=opt_plan,
            batch_seeds=seeds,
            **sop_kwargs,
        )
        assert sop_res.defaulted_to_sop is True
        assert sop_res.d_recipe_score == pytest.approx(0.0)
        assert sop_res.gross_d_descriptor == pytest.approx(0.0)
        assert sop_res.d_net_score == pytest.approx(0.0)
        assert sop_res.d_score == pytest.approx(0.0)
        assert sop_res.d_recipe_eval_se == pytest.approx(0.0)
        assert sop_res.eval_se == pytest.approx(0.0)
        assert sop_res.v_plan_gross == pytest.approx(sop_res.v_standard)
        assert sop_res.lab_spend_drag_d == pytest.approx(0.0)
        if sop_kwargs["lab_spent_dollars"] > 0.0:
            assert sop_res.rd_roi_multiple == pytest.approx(0.0)
        else:
            assert sop_res.rd_roi_multiple is None


def test_spend_55k_vs_28k_leaves_d_recipe_invariant_and_tracks_drag() -> None:
    """Spending $55k vs $28k on the identical recipe must leave D_recipe unchanged (0.0 diff)."""
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=17, tier_id="stub-L1")
    seeds = derive_production_seeds(100_000, 200)
    opt_plan = ProductionPlan(payload={"x": 1.25, "u": 1.40})
    candidate_plan = ProductionPlan(payload={"x": 1.18, "u": 1.22})

    # Scale n_batches so the gap approximates L2 ($353.7k) and $55k is ~15.4% of the gap.
    n_batches_l2_scale = 2_300
    base_score = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=candidate_plan,
        optimum_plan=opt_plan,
        lab_spent_dollars=0.0,
        batch_seeds=seeds,
        n_batches=n_batches_l2_scale,
    )
    gap = base_score.v_optimum - base_score.v_standard
    assert 300_000.0 < gap < 400_000.0

    score_28k = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=candidate_plan,
        optimum_plan=opt_plan,
        lab_spent_dollars=28_000.0,
        batch_seeds=seeds,
        n_batches=n_batches_l2_scale,
        bootstrap_reps=400,
        bootstrap_seed=123,
    )
    score_55k = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="stub-L1",
        plan=candidate_plan,
        optimum_plan=opt_plan,
        lab_spent_dollars=55_000.0,
        batch_seeds=seeds,
        n_batches=n_batches_l2_scale,
        bootstrap_reps=400,
        bootstrap_seed=123,
    )

    # Core capability metric D_recipe and its SE & gross value are strictly spend-invariant
    assert score_55k.d_recipe_score - score_28k.d_recipe_score == 0.0
    assert score_55k.d_recipe_eval_se - score_28k.d_recipe_eval_se == 0.0
    assert score_55k.v_plan_gross - score_28k.v_plan_gross == 0.0

    # Economic efficiency descriptors capture the exact $27k spend delta
    expected_drag_28k = 100.0 * 28_000.0 / gap
    expected_drag_55k = 100.0 * 55_000.0 / gap
    assert score_28k.lab_spend_drag_d == pytest.approx(expected_drag_28k, rel=1e-12, abs=1e-12)
    assert score_55k.lab_spend_drag_d == pytest.approx(expected_drag_55k, rel=1e-12, abs=1e-12)
    assert (score_28k.d_net_score - score_55k.d_net_score) == pytest.approx(
        100.0 * 27_000.0 / gap, rel=1e-12, abs=1e-12
    )
    assert score_28k.rd_roi_multiple is not None and score_55k.rd_roi_multiple is not None
    assert score_28k.rd_roi_multiple > score_55k.rd_roi_multiple
    assert score_28k.rd_roi_multiple / score_55k.rd_roi_multiple == pytest.approx(
        55_000.0 / 28_000.0, rel=1e-12, abs=1e-12
    )
