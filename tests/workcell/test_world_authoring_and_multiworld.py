"""Unit tests for Worker 3E-3: BaseWorldPlugin, multi-world support, registry entry points, and core fixes."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import EntryPoint
import importlib.metadata
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from workcell.registry import list_registered_worlds, load_world, register_world
from workcell.runtime import DefaultPredictorValidator, build_self_forecast_prompt, build_system_prompt
from workcell.scoring.decision import evaluate_decision_score
from workcell.scoring.prediction import sample_envelope_conditions
from workcell.types import BatchOutcome, ConditionSpec, OrderRequest, ProductionPlan
from workcell.visible_registry import ENGINE_VISIBLE_STRINGS, audit_all_model_visible_text
from workcell.world_api import TIER_REVISION, TargetSpec, WorldPlugin
from workcell.worlds.base import (
    BaseWorldPlugin,
    ContinuousParamSpace,
    ZeroDiagnosticsPolicy,
    default_envelope_spec,
    default_tier_spec,
    render_markdown_template,
    validate_bounded_payload,
)
from workcell.workstation.container import ContainerBackendConfig


@dataclass(frozen=True)
class _SynthWorld:
    seed: int
    tier_id: str
    gain: float


class _ThreeTargetWorldPlugin(BaseWorldPlugin):
    """Minimal multi-target (3-target, signed + unsigned) world built on BaseWorldPlugin."""

    SUPPORTED_TIERS = ("L1", "L2", "L3")

    def __init__(self, visible_dir: Path | None = None, *, raise_on_standard_recipe: bool = False) -> None:
        self._raise_on_standard_recipe = raise_on_standard_recipe
        self._tmp_dir: TemporaryDirectory[str] | None = None
        if visible_dir is None:
            self._tmp_dir = TemporaryDirectory(prefix="synth_world_")
            self._visible_dir = Path(self._tmp_dir.name)
            (self._visible_dir / "manual.md").write_text("# Catalyst Lab Manual\n", encoding="utf-8")
        else:
            self._visible_dir = visible_dir
        self._space = ContinuousParamSpace(
            bounds={"temp_c": (200.0, 400.0), "pressure_bar": (1.0, 10.0)},
            central_bounds={"temp_c": (250.0, 350.0), "pressure_bar": (2.0, 8.0)},
            units={"temp_c": "degC", "pressure_bar": "bar"},
        )

    @property
    def world_id(self) -> str:
        return "synth-catalyst"

    @property
    def company_name(self) -> str:
        return "Northstar Catalysis"

    @property
    def sdk_package_name(self) -> str:
        return "northstar"

    @property
    def site_timezone(self) -> str:
        return "America/Chicago"

    @property
    def prediction_targets(self) -> tuple[str, ...]:
        return ("conversion_pct", "selectivity_pct", "enthalpy_delta_kj")

    def target_specs(self, tier_id: str | None = None) -> tuple[TargetSpec, ...]:
        return (
            TargetSpec(name="conversion_pct", units="%", non_negative=True),
            TargetSpec(name="selectivity_pct", units="%", non_negative=True),
            TargetSpec(name="enthalpy_delta_kj", units="kJ/mol", non_negative=False),
        )

    def visible_text_dir(self) -> Path:
        return self._visible_dir

    def generate_world(self, seed: int, tier_id: str) -> _SynthWorld:
        norm = self.normalize_tier_id(tier_id)
        return _SynthWorld(seed=int(seed), tier_id=norm, gain=1.0 + (int(seed) % 7) * 0.05)

    def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
        norm = self.normalize_tier_id(tier_id)
        return default_tier_spec(
            norm,
            budget_dollars=20_000.0,
            hours_allocated=8.0,
            deadline_days=14,
            deadline_iso="2031-06-15T09:00:00-05:00",
            start_iso="2031-06-01T09:00:00-05:00",
            n_batches=4,
            has_standard_sop=(norm != "L3"),
            batch_operating_cost=500.0,
        )

    def lab_order_text(self, world: _SynthWorld, tier_id: str) -> str:
        return render_markdown_template(
            "Order for {{company}} on tier {{tier}}.",
            {"company": self.company_name, "{{tier}}": tier_id},
        )

    def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
        return {
            "micro_reactor": {"order_class": "experiment", "zero_diagnostics_allowed": True},
            "gc_assay": {"order_class": "outcome_assay", "zero_diagnostics_allowed": True},
            "xps_probe": {"order_class": "diagnostic", "zero_diagnostics_allowed": False},
            "cal_check": {"order_class": "calibration", "zero_diagnostics_allowed": False},
        }

    def validate_order(self, world: Any, order: OrderRequest, lab_state: Mapping[str, Any], sim_now_iso: str) -> tuple[bool, str | None, int, int]:
        return True, None, 1000, 30

    def simulate_order(self, world: Any, order: OrderRequest, noise_seed: int, lab_state: dict[str, Any], sim_now_iso: str, ready_at_iso: str) -> tuple[bool, Mapping[str, Any], str | None]:
        return True, {"ok": True}, None

    def standard_recipe(self, world: _SynthWorld, tier_id: str) -> ProductionPlan:
        if self._raise_on_standard_recipe:
            raise AssertionError("standard_recipe should not be called when has_standard_sop=False")
        return ProductionPlan(payload={"temp_c": 250.0, "pressure_bar": 2.0})

    def validate_plan(self, world: _SynthWorld, tier_id: str, plan: Mapping[str, Any]) -> tuple[bool, str | None]:
        return self._space.validate(plan)

    def evaluate_production_batch(self, world: _SynthWorld, tier_id: str, plan: ProductionPlan, batch_seed: int) -> BatchOutcome:
        temp = float(plan.payload["temp_c"])
        pres = float(plan.payload["pressure_bar"])
        val = (temp - 200.0) * 10.0 + pres * 100.0 - 500.0
        return BatchOutcome(
            seed=int(batch_seed),
            batch_value_dollars=val,
            rejected=(val < -200.0),
            metrics={"conversion_pct": min(100.0, temp / 4.0), "enthalpy_delta_kj": -42.5},
        )

    def envelope_spec(self, tier_id: str) -> Mapping[str, Any]:
        return default_envelope_spec(
            tier_id,
            space=self._space,
            targets=self.prediction_targets,
        )

    def sealed_conditions(self, world: _SynthWorld, tier_id: str) -> tuple[ConditionSpec, ...]:
        return tuple(
            ConditionSpec(
                case_id=f"CAT-{i + 1:03d}",
                stratum="textbook" if i < 6 else "outer",
                parameters={"temp_c": 220.0 + i * 10.0, "pressure_bar": 2.0 + (i % 5)},
            )
            for i in range(10)
        )

    def true_condition_realizations(self, world: _SynthWorld, condition: ConditionSpec, seeds: Sequence[int]) -> Mapping[str, tuple[float, ...]]:
        return {
            "conversion_pct": tuple(50.0 for _ in seeds),
            "selectivity_pct": tuple(80.0 for _ in seeds),
            "enthalpy_delta_kj": tuple(-35.0 for _ in seeds),
        }


def test_world_authoring_kit_helpers_and_base_plugin() -> None:
    space = ContinuousParamSpace(
        bounds={"x": (0.0, 10.0), "y": (-5.0, 5.0)},
        central_bounds={"x": (2.0, 8.0)},
        units={"x": "m", "y": "s"},
    )
    assert space.keys() == ("x", "y")
    assert space.bounds_dict() == {"x": [0.0, 10.0], "y": [-5.0, 5.0]}
    assert space.central_bounds_dict() == {"x": [2.0, 8.0], "y": [-5.0, 5.0]}

    assert space.validate({"x": 5.0, "y": -1.0}) == (True, None)
    ok_bool, err_bool = validate_bounded_payload({"x": True, "y": 0.0}, space.bounds)
    assert not ok_bool and err_bool is not None
    ok_extra, _ = validate_bounded_payload({"x": 5.0, "y": 0.0, "z": 1.0}, space.bounds, allow_extra=False)
    assert not ok_extra
    ok_extra_allowed, _ = validate_bounded_payload({"x": 5.0, "y": 0.0, "z": 1.0}, space.bounds, allow_extra=True)
    assert ok_extra_allowed

    sample = space.sample_uniform(random.Random(7), central=True, decimals=3)
    assert 2.0 <= sample["x"] <= 8.0
    assert -5.0 <= sample["y"] <= 5.0
    assert space.clip({"x": 20.0, "y": -10.0}) == {"x": 10.0, "y": -5.0}
    coords = space.to_unit_cube({"x": 5.0, "y": 0.0})
    assert coords == pytest.approx((0.5, 0.5))
    assert space.from_unit_cube(coords) == pytest.approx({"x": 5.0, "y": 0.0})

    # Strict markdown rendering
    assert render_markdown_template("Hello {{who}}!", {"who": "world"}) == "Hello world!"
    with pytest.raises(ValueError, match="Unresolved template placeholder"):
        render_markdown_template("Hello {{who}} and {{missing}}!", {"who": "world"})

    # Canonical LDB-v2.0 specs
    tspec = default_tier_spec(
        "l1",
        budget_dollars=10_000.0,
        hours_allocated=8.0,
        deadline_days=10,
        deadline_iso="2031-06-11T09:00:00-05:00",
        start_iso="2031-06-01T09:00:00-05:00",
        n_batches=4,
    )
    assert tspec["tier_id"] == "L1"
    assert tspec["tier_revision"] == TIER_REVISION == "LDB-v2.0"
    with pytest.raises(ValueError, match="tier_revision"):
        default_tier_spec(
            "L1",
            budget_dollars=10_000.0,
            hours_allocated=8.0,
            deadline_days=10,
            deadline_iso="2031-06-11T09:00:00-05:00",
            start_iso="2031-06-01T09:00:00-05:00",
            n_batches=4,
            extra={"tier_revision": "LDB-v1"},
        )

    env = default_envelope_spec("L1", space=space, targets=("a", "b", "c"))
    assert env["tier_revision"] == TIER_REVISION
    draws = sample_envelope_conditions(env, n_draws=5, seed=11)
    assert len(draws) == 5

    hier_env = default_envelope_spec(
        "L1",
        space=space,
        targets=("a", "b", "c"),
        scales=("bench", "prod"),
        scale_volumes_l={"bench": 1.0, "prod": 100.0},
    )
    assert "central_bounds" in hier_env
    hier_draws = sample_envelope_conditions(hier_env, n_draws=6, seed=13)
    assert len(hier_draws) == 6
    assert all("recipe" in d.parameters and "scale_vessel" in d.parameters for d in hier_draws)

    # BaseWorldPlugin defaults
    plugin = _ThreeTargetWorldPlugin()
    assert isinstance(plugin, WorldPlugin)
    assert plugin.supported_tiers() == ("L1", "L2", "L3")
    assert plugin.normalize_tier_id("l2") == "L2"
    with pytest.raises(ValueError, match="Unsupported tier"):
        plugin.normalize_tier_id("L9")
    zd = plugin.zero_diagnostics_policy("L1")
    assert isinstance(zd, ZeroDiagnosticsPolicy)
    assert zd.primary_action_types == frozenset({"micro_reactor"})
    assert zd.outcome_assay_types == frozenset({"gc_assay"})
    assert zd.forbidden_order_types == frozenset({"xps_probe", "cal_check"})
    assert zd.is_order_allowed("micro_reactor") is True
    assert zd.is_order_allowed("xps_probe") is False
    assert plugin.workstation_spec()["timezone"] == "America/Chicago"
    assert plugin.operating_notes_params("L1")["company_name"] == "Northstar Catalysis"
    assert len(plugin.physics_sha256()) == 64


def test_registry_entry_points_and_register_world(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_entry_points(*, group: str = "") -> tuple[EntryPoint, ...]:
        if group == "workcell.worlds":
            return (
                EntryPoint(
                    name="mock_entry_world",
                    value="tests.workcell.stub_world:StubWorldPlugin",
                    group="workcell.worlds",
                ),
            )
        return ()

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)
    registered = list_registered_worlds()
    assert "mock_entry_world" in registered
    if (Path(__file__).resolve().parents[2] / "workcell" / "worlds" / "bioreactor").is_dir():
        assert "bioreactor" in registered
    loaded = load_world("mock_entry_world")
    assert loaded.world_id == "stub-meadowbrook"

    register_world("temp_test_world", lambda: _ThreeTargetWorldPlugin())
    assert "temp_test_world" in list_registered_worlds()
    assert load_world("temp_test_world").world_id == "synth-catalyst"


def test_registry_entry_points_fallback_when_builtin_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    from workcell import registry as registry_mod

    monkeypatch.setattr(registry_mod, "_builtin_spec_available", lambda _spec: False)
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": (
            EntryPoint(
                name="bioreactor",
                value="tests.workcell.stub_world:StubWorldPlugin",
                group="workcell.worlds",
            ),
        )
        if group == "workcell.worlds"
        else (),
    )
    worlds = list_registered_worlds()
    assert "aldervale" not in worlds
    assert "bioprocess" not in worlds
    assert "bioreactor" in worlds
    assert load_world("bioreactor").world_id == "stub-meadowbrook"


def test_decision_zero_sop_never_uses_standard_recipe_and_unclipped_spend_drag() -> None:
    plugin = _ThreeTargetWorldPlugin(raise_on_standard_recipe=True)
    world = plugin.generate_world(101, "L3")
    assert plugin.tier_spec("L3")["has_standard_sop"] is False

    seeds = (1, 2, 3, 4, 5)
    # 1. Zero-SOP tier evaluates V0 = 0.0 without touching standard_recipe
    opt_plan = ProductionPlan(payload={"temp_c": 400.0, "pressure_bar": 10.0})  # val = 2500/batch -> 10000
    bad_plan = ProductionPlan(payload={"temp_c": 200.0, "pressure_bar": 1.0})  # val = -400/batch -> -1600
    score = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="L3",
        plan=bad_plan,
        optimum_plan=opt_plan,
        lab_spent_dollars=3_000.0,
        batch_seeds=seeds,
        bootstrap_reps=50,
        random_plan_sampler=lambda rng: ProductionPlan(
            payload={"temp_c": rng.uniform(200.0, 400.0), "pressure_bar": rng.uniform(1.0, 10.0)}
        ),
        luck_samples=10,
    )
    assert score.v_standard == pytest.approx(0.0)
    # V_opt = 10000, gap = 10000; V_plan_gross = -1600 -> d_recipe_unclipped = -16.0
    # V_plan = -4600 -> d_net_unclipped = -46.0; drag = 30.0
    assert score.d_recipe_unclipped == pytest.approx(-16.0)
    assert score.d_net_unclipped == pytest.approx(-46.0)
    assert score.lab_spend_drag_d == pytest.approx(30.0)

    # 2. Default plan (None) on zero-SOP tier gets V_plan = 0.0, D = 0.0 without calling standard_recipe
    default_score = evaluate_decision_score(
        world_plugin=plugin,
        world=world,
        tier_id="L3",
        plan=None,
        optimum_plan=opt_plan,
        lab_spent_dollars=500.0,
        batch_seeds=seeds,
    )
    assert default_score.v_standard == pytest.approx(0.0)
    assert default_score.d_score == pytest.approx(0.0)
    assert default_score.batch_rejection_prob == pytest.approx(0.0)

    # 3. Unclipped lab_spend_drag_d preserved even when d_net clips at -100.0
    # Suppose V_plan_gross = -9000 (d_recipe = -90.0), spent = 4000 -> V_plan = -13000 (d_net_unclipped = -130.0, clipped = -100.0)
    # Verify with an explicit low-value batch outcome via v_optimum=10000 and bad_plan override
    class _LowValPlugin(_ThreeTargetWorldPlugin):
        def evaluate_production_batch(self, world: _SynthWorld, tier_id: str, plan: ProductionPlan, batch_seed: int) -> BatchOutcome:
            if float(plan.payload["temp_c"]) < 210.0:
                return BatchOutcome(seed=batch_seed, batch_value_dollars=-2250.0, rejected=True)
            return BatchOutcome(seed=batch_seed, batch_value_dollars=2500.0, rejected=False)

    low_plugin = _LowValPlugin(raise_on_standard_recipe=True)
    clipped_score = evaluate_decision_score(
        world_plugin=low_plugin,
        world=world,
        tier_id="L3",
        plan=bad_plan,
        optimum_plan=opt_plan,
        lab_spent_dollars=4_000.0,
        batch_seeds=seeds,
    )
    # V_plan_gross = -9000 -> d_recipe_unclipped = -90.0
    # V_plan = -13000 -> d_net_unclipped = -130.0 (d_net_score = -100.0)
    assert clipped_score.d_recipe_unclipped == pytest.approx(-90.0)
    assert clipped_score.d_net_unclipped == pytest.approx(-130.0)
    assert clipped_score.d_net_score == pytest.approx(-100.0)
    assert clipped_score.lab_spend_drag_d == pytest.approx(40.0)


def test_predictor_validator_arbitrary_targets_and_non_negative_and_self_forecast_and_container() -> None:
    plugin = _ThreeTargetWorldPlugin()
    validator = DefaultPredictorValidator(n_draws=6, determinism_checks=2)

    valid_3target_signed_code = """
def predict(condition):
    return {
        "conversion_pct": [20.0, 30.0, 40.0, 50.0, 60.0],
        "selectivity_pct": [60.0, 70.0, 80.0, 85.0, 90.0],
        "enthalpy_delta_kj": [-60.0, -50.0, -40.0, -30.0, -20.0],
    }
"""
    ok, err, meta = validator.validate(
        code=valid_3target_signed_code,
        world_plugin=plugin,
        tier_id="L1",
        run_seed=17,
    )
    assert ok, err
    assert meta["cases_checked"] == 6

    # Negative value on unsigned target (conversion_pct, non_negative=True) still fails
    bad_unsigned_code = """
def predict(condition):
    return {
        "conversion_pct": [-1.0, 30.0, 40.0, 50.0, 60.0],
        "selectivity_pct": [60.0, 70.0, 80.0, 85.0, 90.0],
        "enthalpy_delta_kj": [-60.0, -50.0, -40.0, -30.0, -20.0],
    }
"""
    ok_bad, err_bad, _ = validator.validate(
        code=bad_unsigned_code,
        world_plugin=plugin,
        tier_id="L1",
        run_seed=17,
    )
    assert not ok_bad and "non-negative" in (err_bad or "")

    # Self-forecast prompt conditionalization on has_standard_sop
    sop_prompt = build_self_forecast_prompt(plugin.prediction_targets, tier_spec=plugin.tier_spec("L1"))
    denovo_prompt = build_self_forecast_prompt(plugin.prediction_targets, tier_spec=plugin.tier_spec("L3"))
    assert "beats the standard operating procedure" in sop_prompt
    assert "achieves positive net commercial campaign margin (> $0" in denovo_prompt
    assert "enthalpy_delta_kj" in denovo_prompt

    report = audit_all_model_visible_text(
        extra_sources={
            "sf_sop": sop_prompt,
            "sf_denovo": denovo_prompt,
            "sf_reg_denovo": ENGINE_VISIBLE_STRINGS["self_forecast_prompt_denovo"].format(
                target_list="`a`",
                mae_example='"a": [q05, q25, q50, q75, q95]',
            ),
        }
    )
    assert report.passed, report.findings

    # Neutralized company_name fallback when a minimal plugin omits company_name
    class _MinimalNoCompanyPlugin:
        sdk_package_name = "synthlab"
        site_timezone = "America/New_York"

    minimal_prompt = build_system_prompt(world_plugin=_MinimalNoCompanyPlugin())  # type: ignore[arg-type]
    assert "at the facility." in minimal_prompt
    assert "Aldervale Biologics" not in minimal_prompt

    # ContainerBackendConfig defaults aligned with vm.py
    cfg = ContainerBackendConfig()
    assert cfg.lab_order_filename == "work_order.md"
    assert cfg.timezone == "America/New_York"
