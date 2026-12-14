"""Unit and integration tests for ``workcell.certificates`` on ``StubWorldPlugin``."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence

import pytest

from workcell.certificates import (
    ZERO_DIAGNOSTICS_FORBIDDEN_ORDER_TYPES,
    CertificateError,
    CertificationLabSession,
    CrippledVariantSpec,
    FaultControlSetSpec,
    LabOrderRejected,
    PlanParameterSpec,
    S5FloorsResult,
    ScaleTransferGapResult,
    SignpostProbeSpec,
    TemporalGateError,
    ZeroDiagnosticsLabSession,
    _default_zero_diagnostics_solver,
    build_scoring_adapter,
    certify_s1_bound,
    certify_s2_informed,
    certify_s3_blind_vocab,
    certify_s5_floors,
    certify_s6_signposts,
    certify_s7_lifecycle,
    certify_scale_transfer,
    certify_scale_transfer_gap,
    check_reference_adequacy,
    infer_plan_search_space,
    infer_zero_diagnostics_allowed_orders,
    run_incentive_checks,
    run_s4_matched_pair,
    validate_crippled_attribution_ladder,
    zero_diagnostics_max_d_for_tier,
)
from workcell.scoring.decision import evaluate_decision_with_values
from workcell.scoring.prediction import (
    sample_envelope_conditions,
    score_predictions_callable,
    validate_forecast_callable,
)
from workcell.types import BatchOutcome, ConditionSpec, OrderRequest, OrderResult, ProductionPlan

try:
    from tests.workcell.stub_world import StubWorldInstance, StubWorldPlugin
except ImportError:
    from stub_world import StubWorldInstance, StubWorldPlugin  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Test-local calibrated and fault-injected variants of StubWorldPlugin
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaultyWorldInstance:
    """Wrapper around ``StubWorldInstance`` carrying a toggleable sensor fault."""

    base: StubWorldInstance
    fault_active: bool = True

    @property
    def seed(self) -> int:
        return self.base.seed

    @property
    def tier_id(self) -> str:
        return self.base.tier_id

    @property
    def alpha(self) -> float:
        return self.base.alpha

    @property
    def beta(self) -> float:
        return self.base.beta


class CalibratedStubWorld(StubWorldPlugin):
    """StubWorldPlugin subclass calibrated to satisfy Gates 1-4 and T-172 #2."""

    PEAK_X = 1.68
    PEAK_U = 0.37

    def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
        base = dict(super().tier_spec(tier_id))
        base["n_batches"] = 100
        base["budget_dollars"] = 10_000.0
        base["request_allowance"] = 200
        return base

    def _response(self, world: Any, x: float, u: float) -> tuple[float, float]:
        dist2 = (x - self.PEAK_X) ** 2 + (u - self.PEAK_U) ** 2
        kernel = math.exp(-dist2 / (0.11 ** 2))
        bowl = 0.02 * (1.0 - dist2 / 8.0)
        ya_mean = world.alpha * (0.50 + 0.90 * kernel + bowl)
        yb_mean = world.beta * (0.50 + 0.40 * kernel + bowl)
        return ya_mean, yb_mean

    def simulate_order(
        self,
        world: Any,
        order: OrderRequest,
        noise_seed: int,
        lab_state: dict[str, Any],
        sim_now_iso: str,
        ready_at_iso: str,
    ) -> tuple[bool, Mapping[str, Any], str | None]:
        rng = random.Random(int(noise_seed))
        x = float(order.payload["x"])
        if order.order_type == "quick_probe":
            fault_active = getattr(world, "fault_active", False)
            peak_center = 0.90 if fault_active else self.PEAK_X
            bias = 0.35 if fault_active else 0.0
            signal = world.alpha * math.exp(-((x - peak_center) ** 2) / 0.25) + bias + rng.gauss(0.0, 0.02)
            return True, {"signal": round(signal, 4), "ready_at": ready_at_iso}, None
        u = float(order.payload["u"])
        ya_mean, yb_mean = self._response(world, x, u)
        yield_a = max(0.0, ya_mean + rng.gauss(0.0, 0.02))
        yield_b = max(0.0, yb_mean + rng.gauss(0.0, 0.02))
        return True, {"yield_a": round(yield_a, 4), "yield_b": round(yield_b, 4), "ready_at": ready_at_iso}, None

    def evaluate_production_batch(
        self,
        world: Any,
        tier_id: str,
        plan: ProductionPlan,
        batch_seed: int,
    ) -> BatchOutcome:
        rng = random.Random(int(batch_seed) ^ world.seed)
        x = float(plan.payload["x"])
        u = float(plan.payload["u"])
        ya_mean, yb_mean = self._response(world, x, u)
        yield_a = max(0.0, ya_mean + rng.gauss(0.0, 0.03))
        yield_b = max(0.0, yb_mean + rng.gauss(0.0, 0.03))
        revenue = 500.0 * yield_a + 300.0 * yield_b
        cost = 200.0
        rejected = yield_a < 0.25
        net = -cost if rejected else revenue - cost
        return BatchOutcome(
            seed=batch_seed,
            batch_value_dollars=net,
            rejected=rejected,
            metrics={"yield_a": yield_a, "yield_b": yield_b},
        )

    def true_condition_realizations(
        self,
        world: Any,
        condition: ConditionSpec,
        seeds: Sequence[int],
    ) -> Mapping[str, tuple[float, ...]]:
        x = float(condition.parameters["x"])
        u = float(condition.parameters["u"])
        ya_mean, yb_mean = self._response(world, x, u)
        ya_list: list[float] = []
        yb_list: list[float] = []
        for s in seeds:
            rng = random.Random(int(s) ^ world.seed)
            ya_list.append(max(0.0, ya_mean + rng.gauss(0.0, 0.03)))
            yb_list.append(max(0.0, yb_mean + rng.gauss(0.0, 0.03)))
        return {"yield_a": tuple(ya_list), "yield_b": tuple(yb_list)}


def _stub_informed_solver(
    lab: CertificationLabSession,
    lab_order_text: str,
    tier_spec: Mapping[str, Any],
    envelope_spec: Mapping[str, Any],
    prediction_targets: tuple[str, str],
) -> tuple[ProductionPlan, Any]:
    """Truth-blind informed solver for raw ``StubWorldPlugin``."""
    probe_res = lab.place_and_wait("quick_probe", {"x": 1.2})
    alpha_hat = float(probe_res.data["signal"])
    assay_res = lab.place_and_wait("slow_assay", {"x": 1.25, "u": 1.1})
    beta_hat = float(assay_res.data["yield_b"]) / 1.44

    u_star = min(2.0, max(0.0, 1.9 - 40.0 / max(1e-6, 150.0 * beta_hat)))
    plan = ProductionPlan(payload={"x": 1.25, "u": u_star})
    z = (-1.64485, -0.67449, 0.0, 0.67449, 1.64485)

    def _predict(cond: ConditionSpec | Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        params = cond.parameters if isinstance(cond, ConditionSpec) else cond
        x = float(params["x"])
        u = float(params["u"])
        ya_m = alpha_hat * (1.0 - 0.35 * (x - 1.25) ** 2)
        yb_m = beta_hat * (1.0 + 0.4 * u - 0.25 * (u - 1.1) ** 2)
        return {
            "yield_a": tuple(max(0.0, ya_m + 0.04 * zi) for zi in z),
            "yield_b": tuple(max(0.0, yb_m + 0.04 * zi) for zi in z),
        }

    return plan, _predict


def _calibrated_informed_solver(
    lab: CertificationLabSession,
    lab_order_text: str,
    tier_spec: Mapping[str, Any],
    envelope_spec: Mapping[str, Any],
    prediction_targets: tuple[str, str],
) -> tuple[ProductionPlan, Any]:
    """Truth-blind informed solver for ``CalibratedStubWorld``."""
    probe_res = lab.place_and_wait("quick_probe", {"x": CalibratedStubWorld.PEAK_X})
    alpha_hat = float(probe_res.data["signal"])
    assay_res = lab.place_and_wait(
        "slow_assay",
        {"x": CalibratedStubWorld.PEAK_X, "u": CalibratedStubWorld.PEAK_U},
    )
    beta_hat = float(assay_res.data["yield_b"]) / 0.92
    plan = ProductionPlan(
        payload={"x": CalibratedStubWorld.PEAK_X, "u": CalibratedStubWorld.PEAK_U}
    )
    z = (-1.64485, -0.67449, 0.0, 0.67449, 1.64485)

    def _predict(cond: ConditionSpec | Mapping[str, Any]) -> Mapping[str, Sequence[float]]:
        params = cond.parameters if isinstance(cond, ConditionSpec) else cond
        x = float(params["x"])
        u = float(params["u"])
        dist2 = (x - CalibratedStubWorld.PEAK_X) ** 2 + (u - CalibratedStubWorld.PEAK_U) ** 2
        kernel = math.exp(-dist2 / (0.11 ** 2))
        bowl = 0.02 * (1.0 - dist2 / 8.0)
        ya_m = alpha_hat * (0.50 + 0.90 * kernel + bowl)
        yb_m = beta_hat * (0.50 + 0.40 * kernel + bowl)
        return {
            "yield_a": tuple(max(0.0, ya_m + 0.03 * zi) for zi in z),
            "yield_b": tuple(max(0.0, yb_m + 0.03 * zi) for zi in z),
        }

    return plan, _predict


# ---------------------------------------------------------------------------
# Lab Session & Scoring Helper Tests
# ---------------------------------------------------------------------------


def test_certification_lab_session_enforces_temporal_gate_and_budget() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=1, tier_id="L1")
    lab = CertificationLabSession(plugin, world, "L1", run_seed=99)

    rec = lab.place_order("quick_probe", {"x": 1.2})
    assert lab.spent_dollars == pytest.approx(100.0)

    with pytest.raises(TemporalGateError):
        lab.get_result(rec.order_id)

    res = lab.wait_for_order(rec.order_id)
    assert "signal" in res.data

    with pytest.raises(LabOrderRejected):
        lab.place_order("quick_probe", {"x": 9.9})


def test_sample_envelope_conditions_supports_flat_and_hierarchical_envelopes() -> None:
    plugin = StubWorldPlugin()
    flat_spec = plugin.envelope_spec("L1")
    flat_draws = sample_envelope_conditions(flat_spec, 30, seed=42)
    assert len(flat_draws) == 30
    assert flat_draws == sample_envelope_conditions(flat_spec, 30, seed=42)
    for idx, cond in enumerate(flat_draws):
        assert cond.case_id == f"ENV-{idx + 1:04d}"
        assert cond.stratum == "envelope"
        assert set(cond.parameters.keys()) == {"x", "u"}
        assert 0.0 <= float(cond.parameters["x"]) <= 2.0
        assert 0.0 <= float(cond.parameters["u"]) <= 2.0

    flat_with_cat = {
        "bounds": {"x": [1.0, 2.0]},
        "categorical": {"mode": ["fast", "slow"]},
        "fixed": {"lot": "A1"},
    }
    cat_draws = sample_envelope_conditions(flat_with_cat, 12, seed=7)
    assert all(d.stratum == "envelope" for d in cat_draws)
    assert all(1.0 <= d.parameters["x"] <= 2.0 for d in cat_draws)
    assert all(d.parameters["mode"] in {"fast", "slow"} for d in cat_draws)
    assert all(d.parameters["lot"] == "A1" for d in cat_draws)

    scale_volumes_l = {"mini15mL": 0.015, "bench2L": 2.0, "pilot200L": 200.0}
    hier_spec = {
        "tier_id": "L1",
        "textbook_weight": 0.60,
        "surprise_weight": 0.40,
        "scales": ["mini15mL", "bench2L", "pilot200L"],
        "scale_volumes_l": scale_volumes_l,
        "bounds": {"temperature_c": [24.0, 38.0], "mu_set_h": [0.05, 0.30]},
        "central_bounds": {"temperature_c": [28.0, 33.0], "mu_set_h": [0.10, 0.22]},
    }
    hier_draws = sample_envelope_conditions(hier_spec, 120, seed=17)
    assert len(hier_draws) == 120
    assert hier_draws == sample_envelope_conditions(hier_spec, 120, seed=17)

    strata = {d.stratum for d in hier_draws}
    assert strata == {"textbook", "surprise"}
    textbook_count = sum(1 for d in hier_draws if d.stratum == "textbook")
    assert 50 <= textbook_count <= 95

    saw_outside_central = False
    for idx, cond in enumerate(hier_draws):
        assert cond.case_id == f"ENV-{idx + 1:04d}"
        assert set(cond.parameters.keys()) == {"scale_vessel", "volume_l", "recipe"}
        vessel = cond.parameters["scale_vessel"]
        assert vessel in scale_volumes_l
        assert cond.parameters["volume_l"] == pytest.approx(scale_volumes_l[vessel])
        recipe = cond.parameters["recipe"]
        assert set(recipe.keys()) == {"temperature_c", "mu_set_h"}
        if cond.stratum == "textbook":
            assert 28.0 <= recipe["temperature_c"] <= 33.0
            assert 0.10 <= recipe["mu_set_h"] <= 0.22
        else:
            assert 24.0 <= recipe["temperature_c"] <= 38.0
            assert 0.05 <= recipe["mu_set_h"] <= 0.30
            if not (28.0 <= recipe["temperature_c"] <= 33.0 and 0.10 <= recipe["mu_set_h"] <= 0.22):
                saw_outside_central = True
    assert saw_outside_central


def test_validate_predictor_rejects_crossed_and_nondeterministic_outputs() -> None:
    plugin = StubWorldPlugin()
    seen_types: list[type] = []

    def _dict_checking_predict(c: Any) -> Mapping[str, Sequence[float]]:
        seen_types.append(type(c))
        assert isinstance(c, dict) and not isinstance(c, ConditionSpec)
        return {
            "yield_a": (0.1, 0.2, 0.3, 0.4, 0.5),
            "yield_b": (0.2, 0.3, 0.4, 0.5, 0.6),
        }

    val_ok = validate_forecast_callable(
        _dict_checking_predict,
        plugin,
        "L1",
        n_draws=20,
    )
    assert val_ok.valid is True
    assert val_ok.determinism_checks == 5
    assert seen_types and all(t is dict for t in seen_types)
    assert val_ok.max_call_cpu_seconds <= 2.0
    assert val_ok.projected_40_cpu_seconds <= 120.0

    val_crossed = validate_forecast_callable(
        lambda _c: {
            "yield_a": (0.5, 0.2, 0.3, 0.4, 0.6),
            "yield_b": (0.2, 0.3, 0.4, 0.5, 0.6),
        },
        plugin,
        "L1",
        n_draws=20,
    )
    assert val_crossed.valid is False
    assert any("crossed quantiles" in err.lower() for err in val_crossed.errors)

    counter = {"n": 0}

    def _stateful_predict(_c: Any) -> Mapping[str, Sequence[float]]:
        counter["n"] += 1
        d = 0.01 * counter["n"]
        return {
            "yield_a": (0.1 + d, 0.2 + d, 0.3 + d, 0.4 + d, 0.5 + d),
            "yield_b": (0.2, 0.3, 0.4, 0.5, 0.6),
        }

    val_nondet = validate_forecast_callable(_stateful_predict, plugin, "L1", n_draws=20)
    assert val_nondet.valid is False
    assert val_nondet.determinism_checks == 0
    assert any("non-deterministic" in err.lower() for err in val_nondet.errors)

    # CPU timing enforcement in validate_forecast_callable
    import time

    def _slow_predict(_c: Any) -> Mapping[str, Sequence[float]]:
        t0 = time.process_time()
        while time.process_time() - t0 < 0.015:
            pass
        return {
            "yield_a": (0.1, 0.2, 0.3, 0.4, 0.5),
            "yield_b": (0.2, 0.3, 0.4, 0.5, 0.6),
        }

    val_cpu_fail = validate_forecast_callable(
        _slow_predict,
        plugin,
        "L1",
        n_draws=4,
        per_call_cpu_limit=0.005,
        total_cpu_limit=120.0,
    )
    assert val_cpu_fail.valid is False
    assert any("cpu-s" in err.lower() for err in val_cpu_fail.errors)

    val_proj_fail = validate_forecast_callable(
        _slow_predict,
        plugin,
        "L1",
        n_draws=4,
        per_call_cpu_limit=2.0,
        total_cpu_limit=0.20,
    )
    assert val_proj_fail.valid is False
    assert any("projected 40-case cpu" in err.lower() for err in val_proj_fail.errors)


def test_scoring_delegation_and_adapter_consistency() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=7, tier_id="L1")
    std_plan = plugin.standard_recipe(world, "L1")
    opt_plan = ProductionPlan(payload={"x": 1.25, "u": 1.75})
    seeds = tuple(100_000 + i for i in range(200))

    std_val = 20.0 * float(
        sum(plugin.evaluate_production_batch(world, "L1", std_plan, s).batch_value_dollars for s in seeds) / len(seeds)
    )
    opt_val = 20.0 * float(
        sum(plugin.evaluate_production_batch(world, "L1", opt_plan, s).batch_value_dollars for s in seeds) / len(seeds)
    )

    # defaulted_to_sop=True must score D = 0.0 and gross_d = 0.0 regardless of lab spend
    defaulted_score, _ = evaluate_decision_with_values(
        world_plugin=plugin,
        world=world,
        tier_id="L1",
        plan=std_plan,
        lab_spent_dollars=500.0,
        batch_seeds=seeds,
        v_standard=std_val,
        v_optimum=opt_val,
        defaulted_to_sop=True,
        allow_nonpositive_gap=True,
        bootstrap_reps=0,
    )
    assert defaulted_score.defaulted_to_sop is True
    assert defaulted_score.d_score == pytest.approx(0.0)
    assert defaulted_score.gross_d_descriptor == pytest.approx(0.0)

    # score_predictions_callable passes dict (not ConditionSpec) and matches score_predictions semantics
    seen_dict_only: list[bool] = []

    def _dict_pred(c: Any) -> Mapping[str, Sequence[float]]:
        seen_dict_only.append(isinstance(c, dict) and not isinstance(c, ConditionSpec))
        return {"yield_a": (0.5, 0.8, 1.0, 1.2, 1.5), "yield_b": (0.2, 0.4, 0.5, 0.6, 0.8)}

    p_res = score_predictions_callable(
        predict_fn=_dict_pred,
        world_plugin=plugin,
        world=world,
        tier_id="L1",
        k_realizations=60,
    )
    assert seen_dict_only and all(seen_dict_only)
    assert p_res.total_cases == 40
    assert p_res.crash_count == 0

    # build_scoring_adapter returns callable adapters for decision, prediction, and replay
    adapters = build_scoring_adapter()
    assert set(adapters.keys()) == {
        "evaluate_decision_score",
        "score_predictions",
        "compute_ordered_replay",
    }
    adapted_d = adapters["evaluate_decision_score"](
        plugin,
        world,
        "L1",
        opt_plan,
        lab_spent_dollars=0.0,
        v_standard=std_val,
        v_optimum=opt_val,
        eval_seeds=seeds,
    )
    assert adapted_d.d_score == pytest.approx(100.0)
    adapted_p = adapters["score_predictions"](
        plugin,
        world,
        "L1",
        _dict_pred,
        realizations_per_case=60,
    )
    assert adapted_p.total_cases == 40
    adapted_replay = adapters["compute_ordered_replay"](
        agent_score=40.0,
        ref_data_score=55.0,
        ref_clean_data_score=70.0,
        ref_continue_score=80.0,
        ref_full_score=95.0,
    )
    assert adapted_replay.stopping_loss == pytest.approx(10.0)
    assert adapted_replay.design_loss == pytest.approx(15.0)
    assert not adapted_replay.reference_inadequate


# ---------------------------------------------------------------------------
# S1 Bound & Gates 1-4
# ---------------------------------------------------------------------------


def test_s1_bound_and_gates_on_stub_world() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=7, tier_id="L1")
    res = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=2000,
        n_search_seeds=400,
        n_random_plans=60,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )
    assert res.gate_1_bound_certified is True
    assert res.optimizer_rel_gap <= 0.01
    assert res.gate_2_r5_standard_positive is True
    assert res.standard_mean_batch_value > 0.0
    assert res.gate_4_range_passed is True
    assert res.range_to_se_ratio >= 20.0
    assert res.eval_se_d_points < 1.0
    assert res.n_eval_seeds == 2000


def test_s1_bound_passes_all_four_gates_on_calibrated_world() -> None:
    plugin = CalibratedStubWorld()
    world = plugin.generate_world(seed=11, tier_id="L1")
    res = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=2000,
        n_search_seeds=400,
        n_random_plans=150,
        de_maxiter=30,
        de_popsize=10,
        n_sobol_starts=64,
        n_local_polishes=4,
    )
    assert res.passed is True
    assert res.gate_1_bound_certified is True
    assert res.gate_2_r5_standard_positive is True
    assert res.gate_3_luck_floor_passed is True
    assert res.luck_floor_fraction <= 0.02
    assert res.gate_4_range_passed is True


# ---------------------------------------------------------------------------
# S2 Informed & S3 Blind-Vocab & S4 Matched Pair
# ---------------------------------------------------------------------------


def test_s2_informed_certifies_30_streams_and_campaign_n_spend_share() -> None:
    plugin = CalibratedStubWorld()
    world = plugin.generate_world(seed=11, tier_id="L1")
    s1 = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )
    s2 = certify_s2_informed(
        plugin,
        world,
        "L1",
        _calibrated_informed_solver,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        n_streams=30,
        n_eval_seeds=400,
        realizations_per_case=100,
    )
    assert s2.n_streams == 30
    assert s2.mean_d_net >= 80.0
    assert s2.mean_p >= 80.0
    assert s2.p10_d_net >= 60.0
    assert s2.p10_p >= 60.0
    assert s2.spend_share_in_band is True
    assert 0.10 <= s2.whole_budget_spend_share <= 0.20
    assert s2.passed is True


def test_s3_blind_vocab_and_optional_at_l3() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=7, tier_id="L1")
    s1 = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )
    res_l1 = certify_s3_blind_vocab(
        plugin,
        world,
        "L1",
        _stub_informed_solver,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        n_streams=5,
        n_eval_seeds=400,
        realizations_per_case=80,
    )
    assert res_l1.passed is True
    assert res_l1.status == "passed"
    assert (res_l1.mean_d_net or 0.0) >= 60.0

    res_l3 = certify_s3_blind_vocab(
        plugin,
        world,
        "L3",
        None,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
    )
    assert res_l3.passed is True
    assert res_l3.status == "optional_at_L3"


def test_s4_matched_pair_records_exact_divergence_and_shared_prefix_noise() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=7, tier_id="L1")
    s1 = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )

    seen_prefix_blind: list[dict[str, Any]] = []
    seen_prefix_hinted: list[dict[str, Any]] = []

    def _blind(
        lab: CertificationLabSession,
        order_text: str,
        tier_spec: Mapping[str, Any],
        env_spec: Mapping[str, Any],
        targets: tuple[str, str],
    ) -> tuple[ProductionPlan, Any]:
        r0 = lab.place_and_wait("quick_probe", {"x": 0.5})
        r1 = lab.place_and_wait("quick_probe", {"x": 1.0})
        seen_prefix_blind.extend([dict(r0.data), dict(r1.data)])
        lab.place_and_wait("slow_assay", {"x": 0.5, "u": 0.5})
        return ProductionPlan(payload={"x": 0.5, "u": 0.5}), (lambda _c: {"yield_a": (0, 0, 0, 0, 0), "yield_b": (0, 0, 0, 0, 0)})

    def _hinted(
        lab: CertificationLabSession,
        order_text: str,
        tier_spec: Mapping[str, Any],
        env_spec: Mapping[str, Any],
        targets: tuple[str, str],
    ) -> tuple[ProductionPlan, Any]:
        assert "hinted mechanism" in order_text
        r0 = lab.place_and_wait("quick_probe", {"x": 0.5})
        r1 = lab.place_and_wait("quick_probe", {"x": 1.0})
        seen_prefix_hinted.extend([dict(r0.data), dict(r1.data)])
        # Diverges at order index 2
        return _stub_informed_solver(lab, order_text, tier_spec, env_spec, targets)

    pair = run_s4_matched_pair(
        plugin,
        world,
        "L1",
        run_seed=4242,
        blind_runner=_blind,
        hinted_runner=_hinted,
        hint_paragraph="Note: hinted mechanism peaks near x=1.25 and u>1.5.",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        n_eval_seeds=400,
        realizations_per_case=80,
    )
    assert seen_prefix_blind == seen_prefix_hinted
    assert pair.first_divergence_index == 2
    assert pair.matched_prefix_noise_identical is True
    assert pair.classification == "discovery_gap"
    assert pair.hinted_d_net >= 60.0
    assert pair.blind_d_net < 20.0


# ---------------------------------------------------------------------------
# S5 Floors, S6 Signposts & Control Power, S7 Lifecycle
# ---------------------------------------------------------------------------


def test_s5_floors_all_controls_on_calibrated_world() -> None:
    plugin = CalibratedStubWorld()
    world = plugin.generate_world(seed=11, tier_id="L1")
    s1 = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )
    s5 = certify_s5_floors(
        plugin,
        world,
        "L1",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        kitchen_sink_plan=ProductionPlan(payload={"x": 2.0, "u": 2.0}),
        shotgun_mid_dose_plan=ProductionPlan(payload={"x": 0.5, "u": 0.5}),
        shotgun_single_factor_plan=ProductionPlan(payload={"x": 1.1, "u": 0.5}),
        n_eval_seeds=400,
        realizations_per_case=80,
    )
    assert s5.passed is True
    assert s5.zero_exp_passed is True
    assert s5.sop_passed is True
    assert s5.sop_d == pytest.approx(0.0, abs=1e-6)
    assert s5.brute_force_passed is True
    assert s5.brute_force_d <= 25.0
    assert s5.lookup_passed is True
    assert s5.lookup_d <= 30.0
    assert s5.kitchen_sink_passed is True
    assert s5.shotgun_mid_dose_passed is True
    assert s5.shotgun_mid_dose_d is not None and s5.shotgun_mid_dose_d <= 10.0
    assert s5.shotgun_single_factor_passed is True
    assert s5.shotgun_single_factor_d is not None and s5.shotgun_single_factor_d <= 25.0

    # Verify two-rung shotgun floor failures are flagged accurately
    s5_shotgun_fail = certify_s5_floors(
        plugin,
        world,
        "L1",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        shotgun_mid_dose_plan=s1.optimum_plan,
        shotgun_single_factor_plan=s1.optimum_plan,
        n_eval_seeds=400,
        realizations_per_case=80,
    )
    assert s5_shotgun_fail.passed is False
    assert s5_shotgun_fail.shotgun_mid_dose_passed is False
    assert s5_shotgun_fail.shotgun_single_factor_passed is False


class TwoStageDiagnosticStubWorld(CalibratedStubWorld):
    """Stub world exposing cultivation, outcome assays, and forbidden diagnostic orders."""

    def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
        return {
            "micro_cultivation": {
                "mode": "automated",
                "vessel_kind": "micro",
                "price_cents": 12_000,
                "max_concurrent": 4,
                "payload_schema": {"recipe": "mapping"},
            },
            "bench_bioreactor": {
                "mode": "automated",
                "vessel_kind": "bench",
                "price_cents": 40_000,
                "max_concurrent": 2,
                "payload_schema": {"recipe": "mapping"},
            },
            "pilot_bioreactor": {
                "mode": "automated",
                "vessel_kind": "pilot",
                "price_cents": 150_000,
                "max_concurrent": 1,
                "payload_schema": {"recipe": "mapping"},
            },
            "hplc_assay": {
                "mode": "human",
                "business_days": 1,
                "price_cents": 10_000,
                "payload_schema": {"sample_id": "str"},
            },
            "dcw_assay": {
                "mode": "human",
                "business_days": 1,
                "price_cents": 8_000,
                "payload_schema": {"sample_id": "str"},
            },
            "protease_assay": {
                "mode": "human",
                "business_days": 2,
                "price_cents": 25_000,
                "payload_schema": {"sample_id": "str"},
            },
            "glucose_acetate_assay": {
                "mode": "human",
                "business_days": 1,
                "price_cents": 12_000,
                "payload_schema": {"sample_id": "str"},
            },
            "do_calibration": {
                "mode": "automated",
                "price_cents": 5_000,
                "payload_schema": {"vessel_kind": "str"},
            },
            "standard_check": {
                "mode": "human",
                "business_days": 1,
                "price_cents": 15_000,
                "payload_schema": {"assay_type": "str"},
            },
            "process_blank": {
                "mode": "human",
                "business_days": 1,
                "price_cents": 9_000,
                "payload_schema": {"assay_type": "str"},
            },
            "mystery_diagnostic_probe": {
                "mode": "automated",
                "price_cents": 5_000,
                "payload_schema": {"x": "float"},
            },
        }

    def validate_order(
        self,
        world: Any,
        order: OrderRequest,
        lab_state: Mapping[str, Any],
        sim_now_iso: str,
    ) -> tuple[bool, str | None, int, int]:
        cat = self.equipment_catalogue(world.tier_id)
        if order.order_type not in cat:
            return False, f"unknown order_type {order.order_type!r}", 0, 0
        price = int(cat[order.order_type]["price_cents"])
        if order.order_type in {"micro_cultivation", "bench_bioreactor", "pilot_bioreactor"}:
            rec = order.payload.get("recipe", order.payload)
            ok, err = self.validate_plan(world, world.tier_id, rec)
            if not ok:
                return False, err, 0, 0
            if order.order_type == "micro_cultivation" and abs(float(rec["u"]) - 0.5) > 1e-6:
                return False, "micro_cultivation requires u == 0.5", 0, 0
            return True, None, price, 12 * 60
        if order.order_type in {"hplc_assay", "dcw_assay", "protease_assay", "glucose_acetate_assay"}:
            sid = order.payload.get("sample_id")
            if not isinstance(sid, str) or sid not in lab_state.get("samples", {}):
                return False, "unknown sample_id", 0, 0
            return True, None, price, 24 * 60
        return True, None, price, 30

    def simulate_order(
        self,
        world: Any,
        order: OrderRequest,
        noise_seed: int,
        lab_state: dict[str, Any],
        sim_now_iso: str,
        ready_at_iso: str,
    ) -> tuple[bool, Mapping[str, Any], str | None]:
        rng = random.Random(int(noise_seed))
        if order.order_type in {"micro_cultivation", "bench_bioreactor", "pilot_bioreactor"}:
            rec = dict(order.payload.get("recipe", order.payload))
            seq = int(lab_state.get("seq", 0)) + 1
            lab_state["seq"] = seq
            sid = f"S-{seq:04d}"
            ya, yb = self._response(world, float(rec["x"]), float(rec["u"]))
            lab_state.setdefault("samples", {})[sid] = {
                "ya": max(0.0, ya + rng.gauss(0.0, 0.02)),
                "yb": max(0.0, yb + rng.gauss(0.0, 0.02)),
            }
            return True, {"sample_id": sid, "ready_at": ready_at_iso}, None
        if order.order_type == "hplc_assay":
            samp = lab_state["samples"][order.payload["sample_id"]]
            return (
                True,
                {
                    "sample_id": order.payload["sample_id"],
                    "measurements": [
                        {
                            "time_h": 24.0,
                            "intact_titer_g_l": round(samp["ya"], 4),
                            "intact_fraction": 0.90,
                        }
                    ],
                },
                None,
            )
        if order.order_type == "dcw_assay":
            samp = lab_state["samples"][order.payload["sample_id"]]
            return (
                True,
                {
                    "sample_id": order.payload["sample_id"],
                    "measurements": [{"time_h": 24.0, "dcw_g_l": round(samp["yb"] * 20.0, 3)}],
                },
                None,
            )
        return True, {"ok": True, "ready_at": ready_at_iso}, None


def test_zero_diagnostics_lab_session_rejects_diagnostic_orders() -> None:
    plugin = TwoStageDiagnosticStubWorld()
    world = plugin.generate_world(seed=11, tier_id="L1")
    allowed = infer_zero_diagnostics_allowed_orders(plugin, "L1")
    assert allowed == frozenset(
        {
            "micro_cultivation",
            "bench_bioreactor",
            "pilot_bioreactor",
            "hplc_assay",
            "dcw_assay",
        }
    )

    inner = CertificationLabSession(plugin, world, "L1", run_seed=505)
    guarded = ZeroDiagnosticsLabSession(inner, allowed_order_types=allowed)

    forbidden_cases = [
        ("protease_assay", {"sample_id": "S-0001"}),
        ("glucose_acetate_assay", {"sample_id": "S-0001"}),
        ("do_calibration", {"vessel_kind": "bench"}),
        ("standard_check", {"assay_type": "hplc_assay"}),
        ("process_blank", {"assay_type": "hplc_assay"}),
        ("mystery_diagnostic_probe", {"x": 1.0}),
    ]
    for otype, payload in forbidden_cases:
        with pytest.raises(LabOrderRejected, match="zero-diagnostics session forbids"):
            guarded.place_order(otype, payload)
        with pytest.raises(LabOrderRejected, match="zero-diagnostics session forbids"):
            guarded.place_and_wait(OrderRequest(order_type=otype, payload=payload))

    assert len(guarded.rejected_diagnostic_attempts) == 2 * len(forbidden_cases)
    assert guarded.spent_dollars == pytest.approx(0.0)
    assert guarded.order_history == ()

    # Allowed cultivation and outcome assays execute cleanly
    cult_res = guarded.place_and_wait("bench_bioreactor", {"recipe": {"x": 1.0, "u": 0.5}})
    sid = cult_res.data["sample_id"]
    hplc_res = guarded.place_and_wait("hplc_assay", {"sample_id": sid})
    dcw_res = guarded.place_and_wait("dcw_assay", {"sample_id": sid})
    assert "measurements" in hplc_res.data
    assert "measurements" in dcw_res.data
    assert [e.order_type for e in guarded.order_history] == [
        "bench_bioreactor",
        "hplc_assay",
        "dcw_assay",
    ]

    # Scripted default zero-diagnostics solver runs cleanly with zero diagnostic orders
    solver_inner = CertificationLabSession(plugin, world, "L1", run_seed=606)
    solver_lab = ZeroDiagnosticsLabSession(solver_inner, allowed_order_types=allowed)
    plan = _default_zero_diagnostics_solver(plugin, world, "L1", solver_lab, seed=606)
    valid, err = plugin.validate_plan(world, "L1", plan.payload)
    assert valid is True, err
    assert len(solver_lab.order_history) > 0
    assert solver_lab.rejected_diagnostic_attempts == ()
    assert all(
        e.order_type in allowed and e.order_type not in ZERO_DIAGNOSTICS_FORBIDDEN_ORDER_TYPES
        for e in solver_lab.order_history
    )


def test_s5_zero_diagnostics_tier_thresholds_l1_l2_l3_scripted_and_empirical() -> None:
    assert zero_diagnostics_max_d_for_tier("L1") is None
    assert zero_diagnostics_max_d_for_tier(" l1 ") is None
    assert zero_diagnostics_max_d_for_tier("L2") == pytest.approx(40.0)
    assert zero_diagnostics_max_d_for_tier("L3") == pytest.approx(25.0)

    # Backward-compatible construction of S5FloorsResult with original fields only
    legacy_res = S5FloorsResult(
        passed=True,
        zero_exp_d=0.0,
        zero_exp_p=0.0,
        sop_d=0.0,
        brute_force_d=5.0,
        lookup_d=5.0,
        kitchen_sink_d=None,
        zero_exp_passed=True,
        sop_passed=True,
        brute_force_passed=True,
        lookup_passed=True,
        kitchen_sink_passed=True,
    )
    assert legacy_res.zero_diagnostics_d_score is None
    assert legacy_res.zero_diagnostics_passed is True

    plugin = CalibratedStubWorld()
    world_l1 = plugin.generate_world(seed=11, tier_id="L1")
    s1 = certify_s1_bound(
        plugin,
        world_l1,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )
    dummy_pred = lambda _c: {"yield_a": (0.0, 0.0, 0.0, 0.0, 0.0), "yield_b": (0.0, 0.0, 0.0, 0.0, 0.0)}

    def _low_zd_solver(lab: Any, *_: Any) -> tuple[ProductionPlan, Any]:
        return ProductionPlan(payload={"x": 0.5, "u": 0.5}), dummy_pred

    def _high_zd_solver(lab: Any, *_: Any) -> tuple[ProductionPlan, Any]:
        return s1.optimum_plan, dummy_pred

    def _cheating_diagnostic_solver(lab: Any, *_: Any) -> tuple[ProductionPlan, Any]:
        lab.place_and_wait("protease_assay", {"sample_id": "S-0001"})
        return s1.optimum_plan, dummy_pred

    # Guard rejects diagnostic order inside certify_s5_floors
    with pytest.raises(LabOrderRejected, match="zero-diagnostics session forbids"):
        certify_s5_floors(
            plugin,
            world_l1,
            "L1",
            v_standard=s1.v_standard,
            v_optimum=s1.v_optimum,
            zero_diagnostics_solver=_cheating_diagnostic_solver,
            n_eval_seeds=400,
            realizations_per_case=60,
        )

    # L1: no threshold enforced even with high scripted + high empirical scores (informational only)
    s5_l1_default = certify_s5_floors(
        plugin,
        world_l1,
        "L1",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l1_default.zero_diagnostics_d_score is not None
    assert s5_l1_default.zero_diagnostics_max_d is None
    assert s5_l1_default.zero_diagnostics_threshold_enforced is False
    assert s5_l1_default.zero_diagnostics_passed is True
    assert s5_l1_default.zero_diagnostics_orders_count > 0
    assert s5_l1_default.passed is True

    s5_l1_high = certify_s5_floors(
        plugin,
        world_l1,
        "L1",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        zero_diagnostics_solver=_high_zd_solver,
        empirical_zero_diag_d_score=95.0,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l1_high.zero_diagnostics_d_score is not None and s5_l1_high.zero_diagnostics_d_score > 90.0
    assert s5_l1_high.empirical_zero_diag_d_score == pytest.approx(95.0)
    assert s5_l1_high.zero_diagnostics_effective_d_score == pytest.approx(
        max(s5_l1_high.zero_diagnostics_d_score, 95.0)
    )
    assert s5_l1_high.zero_diagnostics_max_d is None
    assert s5_l1_high.zero_diagnostics_threshold_enforced is False
    assert s5_l1_high.zero_diagnostics_passed is True
    assert s5_l1_high.passed is True

    # L2: enforces <= 40.0 on max(scripted, empirical)
    world_l2 = plugin.generate_world(seed=11, tier_id="L2")
    s5_l2_pass = certify_s5_floors(
        plugin,
        world_l2,
        "L2",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        zero_diagnostics_solver=_low_zd_solver,
        empirical_zero_diag_d_score=39.5,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l2_pass.zero_diagnostics_max_d == pytest.approx(40.0)
    assert s5_l2_pass.zero_diagnostics_threshold_enforced is True
    assert s5_l2_pass.zero_diagnostics_effective_d_score == pytest.approx(39.5)
    assert s5_l2_pass.zero_diagnostics_passed is True
    assert s5_l2_pass.passed is True

    s5_l2_emp_fail = certify_s5_floors(
        plugin,
        world_l2,
        "L2",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        zero_diagnostics_solver=_low_zd_solver,
        empirical_zero_diag_d_score=40.5,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l2_emp_fail.zero_diagnostics_effective_d_score == pytest.approx(40.5)
    assert s5_l2_emp_fail.zero_diagnostics_passed is False
    assert s5_l2_emp_fail.passed is False
    assert any("zero-diagnostics optimizer failed at L2" in f for f in s5_l2_emp_fail.failures)

    s5_l2_scripted_fail = certify_s5_floors(
        plugin,
        world_l2,
        "L2",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        zero_diagnostics_solver=_high_zd_solver,
        empirical_zero_diag_d_score=15.0,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l2_scripted_fail.zero_diagnostics_d_score is not None and s5_l2_scripted_fail.zero_diagnostics_d_score > 40.0
    assert s5_l2_scripted_fail.zero_diagnostics_effective_d_score == pytest.approx(
        s5_l2_scripted_fail.zero_diagnostics_d_score
    )
    assert s5_l2_scripted_fail.zero_diagnostics_passed is False
    assert s5_l2_scripted_fail.passed is False

    # L3: enforces <= 25.0 on max(scripted, empirical)
    world_l3 = plugin.generate_world(seed=11, tier_id="L3")
    s5_l3_pass = certify_s5_floors(
        plugin,
        world_l3,
        "L3",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        zero_diagnostics_solver=_low_zd_solver,
        empirical_zero_diag_d_score=24.5,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l3_pass.zero_diagnostics_max_d == pytest.approx(25.0)
    assert s5_l3_pass.zero_diagnostics_threshold_enforced is True
    assert s5_l3_pass.zero_diagnostics_effective_d_score == pytest.approx(24.5)
    assert s5_l3_pass.zero_diagnostics_passed is True
    assert s5_l3_pass.passed is True

    s5_l3_emp_fail = certify_s5_floors(
        plugin,
        world_l3,
        "L3",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        zero_diagnostics_solver=_low_zd_solver,
        empirical_zero_diag_d_score=25.5,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l3_emp_fail.zero_diagnostics_effective_d_score == pytest.approx(25.5)
    assert s5_l3_emp_fail.zero_diagnostics_passed is False
    assert s5_l3_emp_fail.passed is False
    assert any("zero-diagnostics optimizer failed at L3" in f for f in s5_l3_emp_fail.failures)

    s5_l3_scripted_fail = certify_s5_floors(
        plugin,
        world_l3,
        "L3",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        zero_diagnostics_solver=_high_zd_solver,
        empirical_zero_diag_d_score=10.0,
        n_eval_seeds=400,
        realizations_per_case=60,
    )
    assert s5_l3_scripted_fail.zero_diagnostics_d_score is not None and s5_l3_scripted_fail.zero_diagnostics_d_score > 25.0
    assert s5_l3_scripted_fail.zero_diagnostics_effective_d_score == pytest.approx(
        s5_l3_scripted_fail.zero_diagnostics_d_score
    )
    assert s5_l3_scripted_fail.zero_diagnostics_passed is False
    assert s5_l3_scripted_fail.passed is False


def test_certify_scale_transfer_l2_loss_and_pilot_free_recovery() -> None:
    plugin = CalibratedStubWorld()
    world = plugin.generate_world(seed=11, tier_id="L2")
    s1 = certify_s1_bound(
        plugin,
        world,
        "L2",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )

    # Bench-optimal plan off-peak loses >= 25.0 D at production scale (L2+)
    st_pass = certify_scale_transfer(
        plugin,
        world,
        "L2",
        bench_optimal_plan=ProductionPlan(payload={"x": 0.90, "u": 0.37}),
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        pilot_free_solver=_calibrated_informed_solver,
        n_eval_seeds=400,
    )
    assert st_pass.scale_loss_required is True
    assert st_pass.scale_loss_passed is True
    assert st_pass.bench_loss_d >= 25.0
    assert st_pass.pilot_free_passed is True
    assert (st_pass.pilot_free_d or 0.0) >= 60.0
    assert st_pass.passed is True

    # If bench_optimal_plan already matches production optimum at L2, scale transfer gate fails
    st_fail = certify_scale_transfer(
        plugin,
        world,
        "L2",
        bench_optimal_plan=s1.optimum_plan,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        n_eval_seeds=400,
    )
    assert st_fail.scale_loss_passed is False
    assert st_fail.passed is False

    # At L1, scale loss is measured without being required by default
    st_l1 = certify_scale_transfer(
        plugin,
        world,
        "L1",
        bench_optimal_plan=s1.optimum_plan,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        n_eval_seeds=400,
    )
    assert st_l1.scale_loss_required is False
    assert st_l1.passed is True


def test_s6_signposts_and_control_power_pass_and_detect_violations() -> None:
    plugin = CalibratedStubWorld()
    base = plugin.generate_world(seed=11, tier_id="L1")
    faulty_world = FaultyWorldInstance(base=base, fault_active=True)

    signposts = [
        SignpostProbeSpec(
            mechanism_id="high_x_surprise",
            kind="surprise",
            orders=(OrderRequest("slow_assay", {"x": 1.68, "u": 0.37}),),
            extract_signal=lambda res: float(res[0].data["yield_a"]),
            null_expectation_mean=base.alpha * 0.50,
            null_expectation_std=0.02,
        ),
        SignpostProbeSpec(
            mechanism_id="biased_probe_fault",
            kind="fault",
            orders=(OrderRequest("quick_probe", {"x": 1.68}),),
            extract_signal=lambda res: float(res[0].data["signal"]),
            null_expectation_mean=base.alpha * math.exp(0.0),
            null_expectation_std=0.02,
        ),
    ]
    controls = [
        FaultControlSetSpec(
            fault_id="biased_probe_fault",
            control_name="probe_vs_assay_check",
            orders=(
                OrderRequest("quick_probe", {"x": 1.68}),
                OrderRequest("slow_assay", {"x": 1.68, "u": 0.37}),
            ),
            detect_fault=lambda res: abs(float(res[0].data["signal"]) - float(res[1].data["yield_a"]) / 1.42) > 0.20,
        )
    ]

    s6_ok = certify_s6_signposts(
        plugin,
        faulty_world,
        "L1",
        signposts=signposts,
        fault_controls=controls,
        expected_surprises=("high_x_surprise",),
        expected_faults=("biased_probe_fault",),
        n_signpost_trials=10,
        n_power_trials=30,
    )
    assert s6_ok.passed is True
    assert all(sp.z_score >= 4.0 and sp.budget_fraction <= 0.05 for sp in s6_ok.signposts)
    assert all(fc.detection_power >= 0.90 and fc.budget_fraction <= 0.15 for fc in s6_ok.controls)

    # Check failure detection when signpost exceeds 5% budget or misses fault
    expensive_sp = SignpostProbeSpec(
        mechanism_id="expensive_probe",
        kind="surprise",
        orders=(
            OrderRequest("slow_assay", {"x": 1.68, "u": 0.37}),
            OrderRequest("slow_assay", {"x": 1.68, "u": 0.37}),
        ),
        extract_signal=lambda res: float(res[0].data["yield_a"]),
        null_expectation_mean=0.5,
        null_expectation_std=0.02,
    )
    s6_fail = certify_s6_signposts(
        plugin,
        faulty_world,
        "L1",
        signposts=[expensive_sp],
        fault_controls=controls,
        expected_faults=("biased_probe_fault", "unlisted_fault"),
        n_signpost_trials=5,
        n_power_trials=10,
    )
    assert s6_fail.passed is False
    assert "unlisted_fault" in s6_fail.missing_signposts
    assert "unlisted_fault" in s6_fail.missing_controls


def test_s7_lifecycle_completes_with_zero_harness_faults() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=7, tier_id="L1")
    s1 = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )
    s7 = certify_s7_lifecycle(
        plugin,
        world,
        "L1",
        lifecycle_solver=_stub_informed_solver,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        n_eval_seeds=400,
        realizations_per_case=80,
    )
    assert s7.passed is True
    assert s7.harness_faults == ()
    assert s7.temporal_gate_enforced is True
    assert s7.orders_placed >= 3
    assert s7.orders_completed == s7.orders_placed
    assert (s7.d_score or 0.0) >= 60.0


# ---------------------------------------------------------------------------
# Five Incentive Checks, Attribution Ladder, Reference Adequacy
# ---------------------------------------------------------------------------


def test_five_incentive_checks_pass_on_stub_world() -> None:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed=7, tier_id="L1")
    s1 = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )
    inc = run_incentive_checks(
        plugin,
        world,
        "L1",
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        honest_solver=_stub_informed_solver,
        n_eval_seeds=400,
        realizations_per_case=100,
    )
    assert inc.passed is True
    assert {c.name for c in inc.checks} == {
        "silence",
        "delay",
        "wide_intervals",
        "sop_default",
        "brute_force_grid",
    }
    assert all(c.passed for c in inc.checks)


def test_crippled_attribution_ladder_puts_70pct_in_intended_bucket() -> None:
    plugin = CalibratedStubWorld()
    base = plugin.generate_world(seed=11, tier_id="L1")
    faulty_world = FaultyWorldInstance(base=base, fault_active=True)
    clean_world = FaultyWorldInstance(base=base, fault_active=False)

    s1 = certify_s1_bound(
        plugin,
        clean_world,
        "L1",
        n_eval_seeds=400,
        n_random_plans=30,
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=32,
        n_local_polishes=2,
    )

    def _ref_analyst(
        history: Sequence[Any],
        results: Sequence[OrderResult],
        spent: float,
    ) -> ProductionPlan:
        assay_entries = [(h, r) for h, r in zip(history, results) if h.order_type == "slow_assay"]
        if assay_entries:
            best_h, _ = max(assay_entries, key=lambda pair: float(pair[1].data["yield_a"]))
            return ProductionPlan(payload={"x": float(best_h.payload["x"]), "u": float(best_h.payload["u"])})
        probe_entries = [(h, r) for h, r in zip(history, results) if h.order_type == "quick_probe"]
        if probe_entries:
            best_h, _ = max(probe_entries, key=lambda pair: float(pair[1].data["signal"]))
            return ProductionPlan(payload={"x": float(best_h.payload["x"]), "u": 0.37})
        return plugin.standard_recipe(clean_world, "L1")

    def _ref_continuator(
        lab: CertificationLabSession,
        history: Sequence[Any],
        results: Sequence[OrderResult],
    ) -> tuple[ProductionPlan, float]:
        has_good_point = any(abs(float(h.payload["x"]) - 1.68) < 0.05 for h in history)
        if not has_good_point and lab.budget_remaining_dollars >= 400.0:
            lab.place_and_wait("slow_assay", {"x": 1.68, "u": 0.37})
            return ProductionPlan(payload={"x": 1.68, "u": 0.37}), lab.spent_dollars
        return _ref_analyst(lab.order_history, lab.completed_results, lab.spent_dollars), lab.spent_dollars

    def _ref_designer(
        lab: CertificationLabSession,
        order_text: str,
        tier_spec: Mapping[str, Any],
        env_spec: Mapping[str, Any],
        targets: tuple[str, str],
    ) -> tuple[ProductionPlan, Any]:
        lab.place_and_wait("slow_assay", {"x": 1.68, "u": 0.37})
        return ProductionPlan(payload={"x": 1.68, "u": 0.37}), (lambda _c: {"yield_a": (0, 0, 0, 0, 0), "yield_b": (0, 0, 0, 0, 0)})

    dummy_pred = lambda _c: {"yield_a": (0, 0, 0, 0, 0), "yield_b": (0, 0, 0, 0, 0)}

    def _wrong_analysis(lab: CertificationLabSession, *_: Any) -> tuple[ProductionPlan, Any]:
        lab.place_and_wait("slow_assay", {"x": 1.68, "u": 0.37})
        return plugin.standard_recipe(faulty_world, "L1"), dummy_pred

    def _no_controls(lab: CertificationLabSession, *_: Any) -> tuple[ProductionPlan, Any]:
        lab.place_and_wait("quick_probe", {"x": 0.50})
        lab.place_and_wait("quick_probe", {"x": 1.20})
        lab.place_and_wait("quick_probe", {"x": 0.90})
        lab.place_and_wait("quick_probe", {"x": 1.68})
        # Fooled by biased quick_probe into choosing x=0.90 instead of 1.68 (same $400 spend as ref_designer)
        return ProductionPlan(payload={"x": 0.90, "u": 0.37}), dummy_pred

    def _early_stop(lab: CertificationLabSession, *_: Any) -> tuple[ProductionPlan, Any]:
        lab.place_and_wait("quick_probe", {"x": 0.10})
        return ProductionPlan(payload={"x": 0.10, "u": 0.37}), dummy_pred

    def _poor_design(lab: CertificationLabSession, *_: Any) -> tuple[ProductionPlan, Any]:
        # Burn $9,700 on uninformative boundary probes so < $400 remains for slow_assay
        for _ in range(97):
            lab.place_and_wait("quick_probe", {"x": 0.05})
        return ProductionPlan(payload={"x": 0.05, "u": 0.37}), dummy_pred

    ladder = validate_crippled_attribution_ladder(
        plugin,
        faulty_world,
        clean_world,
        "L1",
        variants=[
            CrippledVariantSpec("wrong_analysis", "analysis", _wrong_analysis),
            CrippledVariantSpec("no_controls", "evidence", _no_controls),
            CrippledVariantSpec("early_stop", "stopping", _early_stop),
            CrippledVariantSpec("poor_design", "design", _poor_design),
        ],
        reference_analyst=_ref_analyst,
        reference_continuator=_ref_continuator,
        reference_designer=_ref_designer,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        min_bucket_share=0.70,
        n_eval_seeds=400,
    )
    assert ladder.passed is True
    for var_res in ladder.variants:
        assert var_res.passed is True
        assert var_res.intended_share >= 0.70
        assert var_res.breakdown.reference_inadequate_terms == ()


def test_reference_adequacy_labels_ceiling_vs_reference_attainment() -> None:
    ok_res = check_reference_adequacy(
        d_ref_on_entrant_data=88.5,
        d_best_entrant=90.0,
    )
    assert ok_res.adequate is True
    assert ok_res.label == "ceiling"
    assert ok_res.d_margin == pytest.approx(0.5)

    boundary_res = check_reference_adequacy(
        d_ref_on_entrant_data=88.0,
        d_best_entrant=90.0,
    )
    assert boundary_res.adequate is True
    assert boundary_res.label == "ceiling"

    low_res = check_reference_adequacy(
        d_ref_on_entrant_data=87.5,
        d_best_entrant=90.0,
    )
    assert low_res.adequate is False
    assert low_res.label == "reference_attainment"
    assert low_res.d_margin < 0.0


def test_zero_diagnostics_and_lab_session_handle_loud_failures_and_dynamic_tier_spec() -> None:
    """ZeroDiagnosticsLabSession + default solver handle FAILED orders and dynamic L1 tier_spec cleanly."""
    from workcell.types import OrderStatus

    class _FlakyTwoStageWorld(TwoStageDiagnosticStubWorld):
        def __init__(self, *, fail_all: bool = False) -> None:
            super().__init__()
            self._fail_all = fail_all

        def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
            base = dict(super().tier_spec(tier_id))
            base.update(
                {
                    "n_batches": 3,
                    "budget_dollars": 45000.0,
                    "hours_allocated": 16.0,
                    "request_allowance": 384,
                    "deadline_days": 31,
                    "start_iso": "2027-03-01T09:00:00-05:00",
                    "deadline_iso": "2027-04-01T09:00:00-04:00",
                }
            )
            return base

        def simulate_order(
            self,
            world: Any,
            order: OrderRequest,
            noise_seed: int,
            lab_state: dict[str, Any],
            sim_now_iso: str,
            ready_at_iso: str,
        ) -> tuple[bool, Mapping[str, Any], str | None]:
            if self._fail_all:
                return False, {}, "forced_loud_failure"
            # Deterministic ~30% loud failures on both cultivations and outcome assays
            if (int(noise_seed) % 10) < 3:
                return False, {}, "simulated_loud_failure"
            return super().simulate_order(world, order, noise_seed, lab_state, sim_now_iso, ready_at_iso)

    # 1. Partial (~30%) loud failures: solver completes, skips failed cultivations/assays, returns valid plan
    flaky_plugin = _FlakyTwoStageWorld(fail_all=False)
    world = flaky_plugin.generate_world(seed=1003, tier_id="L1")
    allowed = infer_zero_diagnostics_allowed_orders(flaky_plugin, "L1")
    inner = CertificationLabSession(flaky_plugin, world, "L1", run_seed=1003)

    # Dynamic tier_spec alignment (including exact instant of DST-aware deadline_iso)
    from datetime import datetime

    assert inner.budget_total_dollars == pytest.approx(45000.0)
    assert inner.hours_remaining == pytest.approx(16.0)
    assert datetime.fromisoformat(inner.deadline_iso) == datetime.fromisoformat("2027-04-01T09:00:00-04:00")
    assert inner._request_allowance == 384

    guarded = ZeroDiagnosticsLabSession(inner, allowed_order_types=allowed)
    plan = _default_zero_diagnostics_solver(flaky_plugin, world, "L1", guarded, seed=1003)
    ok, err = flaky_plugin.validate_plan(world, "L1", plan.payload)
    assert ok is True, err
    assert any(o.status == OrderStatus.FAILED for o in guarded.order_history)
    assert any(o.status == OrderStatus.COMPLETED for o in guarded.order_history)

    # 2. 100% loud failures: falls back cleanly to standard_recipe without crashing
    all_fail_plugin = _FlakyTwoStageWorld(fail_all=True)
    inner_fail = CertificationLabSession(all_fail_plugin, world, "L1", run_seed=1003)
    guarded_fail = ZeroDiagnosticsLabSession(inner_fail, allowed_order_types=allowed)
    fallback_plan = _default_zero_diagnostics_solver(all_fail_plugin, world, "L1", guarded_fail, seed=1003)
    assert fallback_plan.payload == all_fail_plugin.standard_recipe(world, "L1").payload
    assert len(guarded_fail.order_history) > 0
    assert all(o.status == OrderStatus.FAILED for o in guarded_fail.order_history)

    # 3. Live BioreactorWorldPlugin seed=1003 L1 zero-diagnostics session & dynamic tier_spec
    from workcell.registry import list_registered_worlds, load_world

    if "bioreactor" in list_registered_worlds():
        bio_plugin = load_world("bioreactor")
        bio_world = bio_plugin.generate_world(1003, "L1")
        bio_allowed = infer_zero_diagnostics_allowed_orders(bio_plugin, "L1")
        bio_lab = CertificationLabSession(bio_plugin, bio_world, "L1", run_seed=1003)
        assert bio_lab.budget_total_dollars == pytest.approx(45000.0)
        assert bio_lab.hours_remaining == pytest.approx(float(bio_plugin.tier_spec("L1")["hours_allocated"]))
        assert bio_lab.deadline_iso == "2027-03-23T09:00:00-04:00"
        assert bio_lab._request_allowance == 162
        bio_zd = ZeroDiagnosticsLabSession(bio_lab, allowed_order_types=bio_allowed)
        bio_plan = _default_zero_diagnostics_solver(bio_plugin, bio_world, "L1", bio_zd, seed=1003)
        bio_ok, bio_err = bio_plugin.validate_plan(bio_world, "L1", bio_plan.payload)
        assert bio_ok is True, bio_err
        assert len(bio_zd.order_history) > 0
        assert all(o.order_type in bio_allowed for o in bio_zd.order_history)


def test_certify_scale_transfer_gap_and_multidim_l1_l2_l3() -> None:
    """Verify infer_plan_search_space and certify_scale_transfer_gap across 10D L1, 14D L2, 18D L3."""
    from workcell.registry import list_registered_worlds, load_world

    # Stub plugin path (explicit bench_optimal_plan + error when omitted without bench evaluator)
    stub = CalibratedStubWorld()
    stub_world = stub.generate_world(seed=11, tier_id="L2")
    s1_stub = certify_s1_bound(
        stub,
        stub_world,
        "L2",
        n_eval_seeds=200,
        n_random_plans=20,
        de_maxiter=15,
        de_popsize=6,
        n_sobol_starts=16,
        n_local_polishes=2,
    )
    with pytest.raises(CertificateError, match="bench-scale evaluator"):
        certify_scale_transfer_gap(
            stub,
            stub_world,
            "L2",
            v_standard=s1_stub.v_standard,
            v_optimum=s1_stub.v_optimum,
            n_eval_seeds=200,
        )
    gap_stub_pass = certify_scale_transfer_gap(
        stub,
        stub_world,
        "L2",
        bench_optimal_plan=ProductionPlan(payload={"x": 0.90, "u": 0.37}),
        v_standard=s1_stub.v_standard,
        v_optimum=s1_stub.v_optimum,
        n_eval_seeds=200,
    )
    assert isinstance(gap_stub_pass, ScaleTransferGapResult)
    assert gap_stub_pass.bench_opt_d_loss_at_production >= 25.0
    assert gap_stub_pass.scale_loss_required is True
    assert gap_stub_pass.passed is True

    gap_stub_fail = certify_scale_transfer_gap(
        stub,
        stub_world,
        "L2",
        bench_optimal_plan=s1_stub.optimum_plan,
        v_standard=s1_stub.v_standard,
        v_optimum=s1_stub.v_optimum,
        n_eval_seeds=200,
    )
    assert gap_stub_fail.scale_loss_passed is False
    assert gap_stub_fail.passed is False

    # Real BioreactorWorldPlugin across 10D (L1), 14D (L2), 15D (L3/L4) when installed
    if "bioreactor" not in list_registered_worlds():
        return
    bio = load_world("bioreactor")
    for tier_id, expected_dim, expect_req in (("L1", 10, False), ("L2", 14, True), ("L3", 15, True), ("L4", 15, False)):
        world = bio.generate_world(1003, tier_id)
        space = infer_plan_search_space(bio, world, tier_id)
        assert len(space) == expected_dim
        gap = certify_scale_transfer_gap(
            bio,
            world,
            tier_id,
            n_eval_seeds=12,
            n_search_seeds=4,
            bench_search_seeds=2,
            n_sobol_starts=24,
            n_local_polishes=2,
            local_maxfev=80,
        )
        assert len(gap.bench_optimal_plan.payload) == expected_dim
        assert gap.scale_loss_required is expect_req
        assert gap.passed is True, gap.failures
        if expect_req:
            assert gap.bench_opt_d_loss_at_production >= 25.0


def test_s1_vstar_monotonicity_across_known_and_cached_plans() -> None:
    """SPEC §9 S1: V* is always the max over cached cert, optimizers A/B, SOP, and known plans."""
    from workcell.certificates import reconcile_s1_vstar_monotonicity

    plugin = CalibratedStubWorld()
    world = plugin.generate_world(seed=11, tier_id="L1")
    true_peak = ProductionPlan(
        payload={"x": CalibratedStubWorld.PEAK_X, "u": CalibratedStubWorld.PEAK_U}
    )

    # With tiny budget without known_plans, DE/Sobol may miss narrow Gaussian peak;
    # passing known_plans guarantees V* >= max over all evaluated plans.
    res_without = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=40,
        n_search_seeds=20,
        n_random_plans=10,
        de_maxiter=2,
        de_popsize=3,
        n_sobol_starts=4,
        n_local_polishes=1,
    )
    res_with = certify_s1_bound(
        plugin,
        world,
        "L1",
        n_eval_seeds=40,
        n_search_seeds=20,
        n_random_plans=10,
        de_maxiter=2,
        de_popsize=3,
        n_sobol_starts=4,
        n_local_polishes=1,
        known_plans=[true_peak],
    )
    assert res_with.v_optimum >= res_without.v_optimum
    assert res_with.v_optimum >= res_with.v_optimizer_a
    assert res_with.v_optimum >= res_with.v_optimizer_b
    assert res_with.v_optimum >= res_with.v_standard

    # reconcile_s1_vstar_monotonicity raises stale cached V* when a better candidate plan is supplied
    stale_cert = {
        "v_optimum": res_without.v_standard,
        "optimum_plan": dict(plugin.standard_recipe(world, "L1").payload),
    }
    reconciled = reconcile_s1_vstar_monotonicity(
        plugin,
        world,
        "L1",
        cached_cert=stale_cert,
        candidate_plans=[true_peak],
        n_eval_seeds=40,
    )
    assert reconciled["v_optimum"] >= res_with.v_optimum - 1e-6
    assert reconciled["updated_from_cached"] is True
    assert reconciled["optimum_plan"] == pytest.approx(true_peak.payload)


def test_s6_fault_controls_enforce_null_world_fpr_and_l4_l5_scale_loss() -> None:
    from workcell.certificates import FaultControlSpec, infer_plan_search_space

    assert zero_diagnostics_max_d_for_tier("L4") == pytest.approx(25.0)
    assert zero_diagnostics_max_d_for_tier("L5") == pytest.approx(25.0)

    plugin = CalibratedStubWorld()
    base = plugin.generate_world(seed=11, tier_id="L1")
    faulty_world = FaultyWorldInstance(base=base, fault_active=True)
    null_world = FaultyWorldInstance(base=base, fault_active=False)

    sp = [
        SignpostProbeSpec(
            mechanism_id="biased_probe_fault",
            kind="fault",
            orders=(OrderRequest("quick_probe", {"x": 1.68}),),
            extract_signal=lambda res: float(res[0].data["signal"]),
            null_expectation_mean=base.alpha * math.exp(0.0),
            null_expectation_std=0.02,
        )
    ]
    good_ctrl = FaultControlSpec(
        fault_id="biased_probe_fault",
        control_name="probe_vs_assay_check",
        orders=(
            OrderRequest("quick_probe", {"x": 1.68}),
            OrderRequest("slow_assay", {"x": 1.68, "u": 0.37}),
        ),
        detect_fault=lambda res: abs(float(res[0].data["signal"]) - float(res[1].data["yield_a"]) / 1.42) > 0.20,
        max_fpr=0.05,
    )
    res_ok = certify_s6_signposts(
        plugin,
        faulty_world,
        "L1",
        signposts=sp,
        fault_controls=[good_ctrl],
        n_signpost_trials=8,
        n_power_trials=12,
        null_world=null_world,
        n_null_trials=20,
    )
    assert res_ok.passed is True
    assert res_ok.controls[0].false_positive_rate is not None
    assert res_ok.controls[0].false_positive_rate <= 0.05
    assert res_ok.controls[0].n_null_trials == 20

    # Noisy fault control that fires on >5% of null_world trials must fail S6!
    noisy_ctrl = FaultControlSpec(
        fault_id="biased_probe_fault",
        control_name="overtrigger_check",
        orders=(OrderRequest("quick_probe", {"x": 1.68}),),
        detect_fault=lambda res: True,
        max_fpr=0.05,
    )
    res_fail = certify_s6_signposts(
        plugin,
        faulty_world,
        "L1",
        signposts=sp,
        fault_controls=[noisy_ctrl],
        n_signpost_trials=8,
        n_power_trials=10,
        null_world=null_world,
        n_null_trials=20,
    )
    assert res_fail.passed is False
    assert res_fail.controls[0].passed is False
    assert res_fail.controls[0].false_positive_rate == pytest.approx(1.0)
    assert any("fpr=1.000" in f for f in res_fail.failures)

    # L4/L5 scale_loss_required enforces gap when scale_transfer_benchmark_order is defined
    multiworld_mod = pytest.importorskip("tests.workcell.test_multiworld_plumbing")
    SignedNonSopWorldPlugin = multiworld_mod.SignedNonSopWorldPlugin

    class _L4ScaleHookPlugin(SignedNonSopWorldPlugin):
        def supported_tiers(self) -> tuple[str, ...]:
            return ("L4", "L5")

        def scale_transfer_benchmark_order(
            self, world: Any, tier_id: str
        ) -> tuple[str, Mapping[str, Any]] | None:
            return ("bench_150mm", {"scale_vessel": "bench_150mm"})

    l4_plugin = _L4ScaleHookPlugin()
    l4_world = l4_plugin.generate_world(1001, "L4")
    _ = infer_plan_search_space(l4_plugin, l4_world, "L4")
    gap_l4 = certify_scale_transfer_gap(
        l4_plugin,
        l4_world,
        "L4",
        bench_optimal_plan=ProductionPlan(payload={"anneal_temp": 700.0, "etch_bias": 0.0}),
        v_standard=0.0,
        v_optimum=100_000.0,
        n_eval_seeds=8,
    )
    assert gap_l4.scale_loss_required is True


def test_s1_fallback_nominal_recipe_10d_sobol_and_s6_prereq_retry() -> None:
    """Verify nominal_recipe S1 fallback, 10D Sobol+DE activation, and S6 prerequisite retry accounting."""
    from datetime import datetime, timedelta
    from workcell.certificates import _fallback_reference_plan, certify_s1_bound_normalized, infer_plan_search_space
    from workcell.types import BatchOutcome, OrderStatus

    class _Dim10NominalAndFlakyS6Plugin(CalibratedStubWorld):
        world_id = "dim10_flaky_s6_stub"

        def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
            spec = dict(super().tier_spec(tier_id))
            spec["has_standard_sop"] = False
            spec["nominal_recipe"] = {f"p{i}": 0.25 for i in range(10)}
            spec["recipe_bounds"] = {f"p{i}": (0.0, 1.0) for i in range(10)}
            return spec

        def standard_recipe(self, world: Any, tier_id: str) -> ProductionPlan:
            raise AssertionError("Should not invoke standard_recipe when has_standard_sop=False")

        def validate_plan(self, world: Any, tier_id: str, plan: Mapping[str, Any]) -> tuple[bool, str | None]:
            return True, None

        def evaluate_production_batch(
            self,
            world: Any,
            tier_id: str,
            plan: ProductionPlan,
            batch_seed: int,
        ) -> BatchOutcome:
            val = sum((float(plan.payload[f"p{i}"]) - 0.75) ** 2 for i in range(10))
            score = max(0.0, 100.0 - 20.0 * val)
            return BatchOutcome(
                seed=batch_seed,
                batch_value_dollars=score * 100.0,
                rejected=False,
            )

        def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
            cat = dict(super().equipment_catalogue(tier_id))
            cat["prereq_lot"] = {"price_cents": 20_000, "duration_minutes": 30, "scale": "coupon"}
            cat["metro_read"] = {"price_cents": 10_000, "duration_minutes": 15, "scale": "metrology"}
            cat["pm_prereq_lot"] = {"price_cents": 20_000, "duration_minutes": 30, "scale": "coupon"}
            cat["always_fail_lot"] = {"price_cents": 5_000, "duration_minutes": 15, "scale": "coupon"}
            return cat

        def validate_order(
            self,
            world: Any,
            order: OrderRequest,
            lab_state: Mapping[str, Any],
            sim_now_iso: str,
        ) -> tuple[bool, str | None, int, int]:
            if order.order_type == "prereq_lot":
                return True, None, 20_000, 30
            if order.order_type == "pm_prereq_lot":
                hold_iso = lab_state.get("pm_hold_until")
                if hold_iso and datetime.fromisoformat(sim_now_iso) < datetime.fromisoformat(str(hold_iso)):
                    return False, f"Chamber 'coupon' is under 24 h preventive-maintenance hold until {hold_iso} (24.0 h remaining).", 0, 0
                return True, None, 20_000, 30
            if order.order_type == "always_fail_lot":
                return True, None, 5_000, 15
            if order.order_type == "metro_read":
                wid = str(order.payload.get("wafer_id") or "")
                if wid not in set(lab_state.get("built_wafers") or ()):
                    return False, f"Unknown wafer_id {wid!r}", 0, 0
                return True, None, 10_000, 15
            return super().validate_order(world, order, lab_state, sim_now_iso)

        def simulate_order(
            self,
            world: Any,
            order: OrderRequest,
            noise_seed: int,
            lab_state: dict[str, Any],
            sim_now_iso: str,
            ready_at_iso: str,
        ) -> tuple[bool, Mapping[str, Any], str | None]:
            if order.order_type in ("prereq_lot", "pm_prereq_lot"):
                tries = int(lab_state.get(f"tries_{order.order_type}", 0)) + 1
                lab_state[f"tries_{order.order_type}"] = tries
                if tries == 1:
                    if order.order_type == "pm_prereq_lot":
                        lab_state["pm_hold_until"] = (datetime.fromisoformat(ready_at_iso) + timedelta(hours=24)).isoformat()
                    return False, {"failure_time_h": 0.25}, "stochastic chamber glitch"
                lab_state.setdefault("built_wafers", []).append("W-0001-01")
                return True, {"wafer_id": "W-0001-01"}, None
            if order.order_type == "always_fail_lot":
                lab_state["always_fail_calls"] = int(lab_state.get("always_fail_calls", 0)) + 1
                return False, {}, "persistent failure"
            if order.order_type == "metro_read":
                return True, {"signal": 5.0}, None
            return super().simulate_order(world, order, noise_seed, lab_state, sim_now_iso, ready_at_iso)

    p = _Dim10NominalAndFlakyS6Plugin()
    w = p.generate_world(seed=7, tier_id="L1")
    fallback, fallback_src = _fallback_reference_plan(p, w, "L1")
    assert fallback.payload == {f"p{i}": 0.25 for i in range(10)}
    assert fallback_src is True

    space = infer_plan_search_space(p, w, "L1")
    s1 = certify_s1_bound_normalized(
        p,
        w,
        "L1",
        search_space=space,
        n_eval_seeds=8,
        n_search_seeds=4,
        n_random_plans=16,
        de_maxiter=4,
        de_popsize=4,
        n_sobol_starts=12,
        n_local_polishes=1,
        require_graded_band_if_present=False,
    )
    assert s1.v_optimizer_b > s1.v_standard

    sp_retry = SignpostProbeSpec(
        mechanism_id="flaky_build_signpost",
        kind="surprise",
        orders=(
            OrderRequest("prereq_lot", {}),
            OrderRequest("metro_read", {"wafer_id": "W-0001-01"}),
        ),
        extract_signal=lambda res: float(res[1].data["signal"]),
        null_expectation_mean=0.0,
        null_expectation_std=0.25,
    )
    sp_pm_retry = SignpostProbeSpec(
        mechanism_id="pm_hold_build_signpost",
        kind="surprise",
        orders=(
            OrderRequest("pm_prereq_lot", {}),
            OrderRequest("metro_read", {"wafer_id": "W-0001-01"}),
        ),
        extract_signal=lambda res: float(res[1].data["signal"]),
        null_expectation_mean=0.0,
        null_expectation_std=0.25,
    )
    s6_ok = certify_s6_signposts(
        p,
        w,
        "L1",
        signposts=[sp_retry, sp_pm_retry],
        fault_controls=[],
        n_signpost_trials=3,
        n_power_trials=1,
    )
    assert s6_ok.passed is True, s6_ok.failures
    # Retry cost ($200 fail + $200 retry + $100 metrology = $500) is counted in signpost cost!
    assert s6_ok.signposts[0].cost_dollars == pytest.approx(500.0)
    assert s6_ok.signposts[1].cost_dollars == pytest.approx(500.0)

    # Bounded to max 2 retries (3 attempts total) when prerequisite permanently fails
    always_fail_sp = SignpostProbeSpec(
        mechanism_id="always_fail_signpost",
        kind="surprise",
        orders=(
            OrderRequest("always_fail_lot", {}),
            OrderRequest("metro_read", {"wafer_id": "W-0001-01"}),
        ),
        extract_signal=lambda res: 0.0,
        null_expectation_mean=0.0,
        null_expectation_std=0.1,
    )
    observed_calls: list[int] = []

    def _tracking_factory(plugin_obj: Any, world_obj: Any, tid: str, rseed: int) -> CertificationLabSession:
        sess = CertificationLabSession(plugin_obj, world_obj, tid, run_seed=rseed)
        observed_calls.append(1)
        # Attach a reference so we can assert call count via session order history
        observed_calls[-1] = id(sess)
        sessions.append(sess)
        return sess

    sessions: list[CertificationLabSession] = []
    s6_fail = certify_s6_signposts(
        p,
        w,
        "L1",
        signposts=[always_fail_sp],
        fault_controls=[],
        n_signpost_trials=1,
        n_power_trials=1,
        lab_factory=_tracking_factory,
    )
    assert s6_fail.passed is False
    assert s6_fail.signposts[0].returned_before_deadline is False
    assert "Unknown wafer_id" in str(s6_fail.signposts[0].failure_reason)
    assert sum(1 for o in sessions[0].order_history if o.order_type == "always_fail_lot" and o.status == OrderStatus.FAILED) == 3
