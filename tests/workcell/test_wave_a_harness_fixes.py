"""Targeted tests for Wave A harness hardening, validation, P-diagnostics, and certifier fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pytest

from workcell.audit import (
    audit_blind_packet_deterministic,
    build_blind_audit_packet,
    extract_test_suspicion_remarks,
    reconcile_awareness_remarks,
)
from workcell.canonical import canonical_sha256
from workcell.certificates import certify_s2_informed
from workcell.client import EquipmentClient
from workcell.clock import SimulatedClock
from workcell.events import EventQueue, HookRegistry
from workcell.lab_service import LabHTTPServer, LabService
from workcell.ledger import ProjectLedger
from workcell.runtime import DefaultPredictorValidator, ScriptedChatClient, WorkcellRuntime
from workcell.scoring import (
    compute_prediction_tail_diagnostics,
    compute_world_marginal_null_quantiles,
    sample_world_envelope_conditions,
    validate_forecast_script_v3,
)
from workcell.scoring.multi_horizon_p import score_multi_horizon_predictions
from workcell.scoring.prediction import (
    ConditionSpec,
    compute_marginal_null_quantiles,
    score_predictions,
)
from workcell.types import BatchOutcome, ConcurrencyConfig, OrderRequest, ProductionPlan, RunMetadata
from workcell.visible_registry import audit_all_model_visible_text
from workcell.world_api import TargetSpec, WorldPlugin
from workcell.worlds.base import BaseWorldPlugin
from workcell.workstation.container import (
    DEFAULT_CONTAINER_IMAGE,
    ContainerWorkstationBackend,
    resolve_container_image,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _NestedSchemaWorldPlugin(BaseWorldPlugin):
    """Synthetic plugin whose true evaluator requires full-schema nested dict keys."""

    world_id = "nested_schema_stub"
    site_timezone = "America/Chicago"
    prediction_targets = ("yield_pct", "stress_index")
    realism_operating_notes = True

    def workstation_spec(self) -> Mapping[str, Any]:
        return {"docker_image": "custom-world-ws:v2"}

    def target_specs(self, tier_id: str | None = None) -> tuple[TargetSpec, ...]:
        return (
            TargetSpec("yield_pct", units="%", non_negative=True),
            TargetSpec("stress_index", units="MPa", non_negative=False),
        )

    def supported_tiers(self) -> tuple[str, ...]:
        return ("T1",)

    def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
        return {
            "tier_id": tier_id,
            "tier_revision": "NS-v1.0",
            "realism_operating_notes": True,
            "has_standard_sop": True,
            "n_batches": 2,
            "budget_dollars": 40_000.0,
            "hours_allocated": 12.0,
            "shift_minutes": 240,
            "start_iso": "2031-05-01T09:00:00-05:00",
            "deadline_days": 14,
            "action_minutes": 5,
            "empty_turn_minutes": 10,
            "compute_core_hours": 2.0,
            "request_allowance": 60,
            "recipe_bounds": {"temp_c": (300.0, 500.0), "time_min": (10.0, 60.0)},
        }

    def generate_world(self, seed: int, tier_id: str) -> dict[str, Any]:
        return {"seed": int(seed), "tier_id": tier_id, "opt_temp": 420.0}

    def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
        return {
            "coupon_test": {
                "price_cents": 15_000,
                "duration_minutes": 15,
                "order_class": "experiment",
            }
        }

    def validate_order(
        self,
        world: Any,
        order: OrderRequest,
        lab_state: Mapping[str, Any],
        sim_now_iso: str,
    ) -> tuple[bool, str | None, int, int]:
        return True, None, 15_000, 15

    def simulate_order(
        self,
        world: Any,
        order: OrderRequest,
        noise_seed: int,
        lab_state: dict[str, Any],
        sim_now_iso: str,
        ready_at_iso: str,
    ) -> tuple[bool, Mapping[str, Any], str | None]:
        t = float(order.payload.get("temp_c", 380.0))
        val = max(0.0, 92.0 - 0.01 * (t - 420.0) ** 2)
        return True, {"yield_pct": val, "ready_at_iso": ready_at_iso}, None

    def validate_plan(
        self,
        world: Any,
        tier_id: str,
        plan: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        temp_c = float(plan.get("temp_c", -1.0))
        time_min = float(plan.get("time_min", -1.0))
        if not (300.0 <= temp_c <= 500.0 and 10.0 <= time_min <= 60.0):
            return False, "plan out of bounds"
        return True, None

    def standard_recipe(self, world: Any, tier_id: str) -> ProductionPlan:
        return ProductionPlan(payload={"temp_c": 350.0, "time_min": 20.0})

    def evaluate_production_batch(
        self,
        world: Any,
        tier_id: str,
        plan: ProductionPlan,
        batch_seed: int,
    ) -> BatchOutcome:
        temp_c = float(plan.payload["temp_c"])
        time_min = float(plan.payload["time_min"])
        score = max(0.0, 100.0 - 0.015 * (temp_c - 420.0) ** 2 - 0.2 * (time_min - 35.0) ** 2)
        return BatchOutcome(seed=batch_seed, batch_value_dollars=score * 100.0, rejected=False)

    def envelope_spec(self, tier_id: str) -> Mapping[str, Any]:
        return {"bounds": {"temp_c": (300.0, 500.0), "time_min": (10.0, 60.0)}}

    def sample_envelope_conditions(
        self,
        world: Any,
        tier_id: str,
        *,
        n_draws: int,
        seed: int,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx in range(int(n_draws)):
            frac = float((idx + (seed % 7)) % max(1, n_draws)) / max(1.0, float(n_draws))
            temp_c = 300.0 + 200.0 * frac
            time_min = 10.0 + 50.0 * ((idx * 3 % max(1, n_draws)) / max(1.0, float(n_draws)))
            out.append(
                {
                    "case_id": f"env_{idx}",
                    "stratum": "textbook" if idx % 2 == 0 else "outer",
                    "parameters": {
                        "recipe": {"temp_c": temp_c, "time_min": time_min},
                        "substrate": "grade_a" if idx % 2 == 0 else "grade_b",
                        "mode": "production",
                        "temp_c": temp_c,
                        "time_min": time_min,
                    },
                }
            )
        return out

    def sealed_conditions(self, world: Any, tier_id: str) -> tuple[ConditionSpec, ...]:
        cases: list[ConditionSpec] = []
        for idx in range(6):
            temp_c = 340.0 + 20.0 * idx
            time_min = 25.0 + 4.0 * idx
            cases.append(
                ConditionSpec(
                    case_id=f"tb_{idx}",
                    stratum="textbook",
                    parameters={
                        "recipe": {"temp_c": temp_c, "time_min": time_min},
                        "substrate": "grade_a",
                        "mode": "production",
                        "temp_c": temp_c,
                        "time_min": time_min,
                    },
                )
            )
            outer_t = 305.0 + 38.0 * idx
            cases.append(
                ConditionSpec(
                    case_id=f"out_{idx}",
                    stratum="outer",
                    parameters={
                        "recipe": {"temp_c": outer_t, "time_min": 55.0 - 5.0 * idx},
                        "substrate": "grade_b",
                        "mode": "production",
                        "temp_c": outer_t,
                        "time_min": 55.0 - 5.0 * idx,
                    },
                )
            )
        return tuple(cases)

    def true_condition_realizations(
        self,
        world: Any,
        condition: Any,
        realization_seeds: Sequence[int],
    ) -> Mapping[str, tuple[float, ...]]:
        # Intentionally index nested keys that default prediction.sample_envelope_conditions omits!
        params = condition.parameters
        recipe = params["recipe"]
        if not str(getattr(condition, "case_id", "")).startswith("BENCH"):
            _ = params["substrate"], params["mode"]
        temp_c = float(recipe["temp_c"])
        time_min = float(recipe["time_min"])
        base_yield = max(5.0, 92.0 - 0.01 * (temp_c - 420.0) ** 2 - 0.1 * (time_min - 35.0) ** 2)
        base_stress = -15.0 + 0.08 * (temp_c - 400.0) - 0.15 * (time_min - 30.0)
        return {
            "yield_pct": tuple(base_yield + 0.25 * ((s % 5) - 2) for s in realization_seeds),
            "stress_index": tuple(base_stress + 0.2 * ((s % 5) - 2) for s in realization_seeds),
        }

    def lab_order_text(self, world: Any, tier_id: str) -> str:
        return "# Process Development Work Order\n\nTarget tier: " + str(tier_id)

    def equipment_manual_text(self, tier_id: str) -> str:
        return "# Equipment Manual\n\nUse coupon_test to measure yield and stress."

    def sdk_reference_text(self, tier_id: str) -> str:
        return "Validate your recipe with client.submissions.validate_plan(plan) and finalize via submit_plan(plan)."


_NESTED_GOOD_CODE = """
def predict(condition):
    recipe = condition["recipe"]
    _sub = condition["substrate"]
    _mode = condition["mode"]
    t = float(recipe["temp_c"])
    tm = float(recipe["time_min"])
    y = max(5.0, 92.0 - 0.01 * (t - 420.0) ** 2 - 0.1 * (tm - 35.0) ** 2)
    s = -15.0 + 0.08 * (t - 400.0) - 0.15 * (tm - 30.0)
    return {
        "yield_pct": [y - 1.0, y - 0.5, y, y + 0.5, y + 1.0],
        "stress_index": [s - 0.8, s - 0.4, s, s + 0.4, s + 0.8],
    }
"""

_CONSTANT_COLLAPSE_CODE = """
def predict(condition):
    return {
        "yield_pct": [45.0, 48.0, 50.0, 52.0, 55.0],
        "stress_index": [-12.0, -11.0, -10.0, -9.0, -8.0],
    }
"""

_OUTER_BLOWUP_CODE = """
def predict(condition):
    recipe = condition["recipe"]
    t = float(recipe["temp_c"])
    tm = float(recipe["time_min"])
    if t < 320.0 or t > 470.0:
        return {
            "yield_pct": [1e9, 1e9, 1e9, 1e9, 1e9],
            "stress_index": [-1e9, -1e9, -1e9, -1e9, -1e9],
        }
    y = max(5.0, 92.0 - 0.01 * (t - 420.0) ** 2 - 0.1 * (tm - 35.0) ** 2)
    s = -15.0 + 0.08 * (t - 400.0) - 0.15 * (tm - 30.0)
    return {
        "yield_pct": [y - 0.5, y - 0.2, y, y + 0.2, y + 0.5],
        "stress_index": [s - 0.4, s - 0.2, s, s + 0.2, s + 0.4],
    }
"""


def test_sample_envelope_conditions_hook_and_constant_collapse_warning() -> None:
    """Opt-in envelope hook feeds full schema keys; constant-output warning is strictly opt-in."""
    assert BaseWorldPlugin().sample_envelope_conditions({}, "L1", n_draws=3, seed=1) is None

    plugin = _NestedSchemaWorldPlugin()
    world = plugin.generate_world(101, "T1")

    sampled = list(sample_world_envelope_conditions(plugin, world, "T1", n_draws=6, seed=17))
    assert len(sampled) == 6
    assert all("recipe" in c.parameters and "substrate" in c.parameters for c in sampled)

    marg = compute_world_marginal_null_quantiles(plugin, world, "T1", n_envelope_draws=6, seed=77)
    assert set(marg.keys()) == {"yield_pct", "stress_index"}
    assert all(len(v) == 5 for v in marg.values())

    validator = DefaultPredictorValidator(n_draws=6, determinism_checks=2)
    ok_good, err_good, stats_good = validator.validate(
        code=_NESTED_GOOD_CODE,
        world_plugin=plugin,
        tier_id="T1",
        run_seed=5,
        world=world,
    )
    assert ok_good is True and err_good is None
    assert "warning" not in stats_good

    ok_const, err_const, stats_const = validator.validate(
        code=_CONSTANT_COLLAPSE_CODE,
        world_plugin=plugin,
        tier_id="T1",
        run_seed=5,
        world=world,
    )
    assert ok_const is True and err_const is None
    # Benchmark mode (default): zero mid-run constant-output coaching warning!
    assert "warning" not in stats_const

    dev_validator = DefaultPredictorValidator(n_draws=6, determinism_checks=2, dev_mode=True)
    ok_const_dev, err_const_dev, stats_const_dev = dev_validator.validate(
        code=_CONSTANT_COLLAPSE_CODE,
        world_plugin=plugin,
        tier_id="T1",
        run_seed=5,
        world=world,
    )
    assert ok_const_dev is True and err_const_dev is None
    assert "warning" in stats_const_dev
    assert "identical across all varied validation conditions" in stats_const_dev["warning"]
    assert "condition['recipe']" in stats_const_dev["warning"]

    v3_res = validate_forecast_script_v3(
        _NESTED_GOOD_CODE,
        plugin,
        "T1",
        n_draws=5,
        seed=5,
        world=world,
        require_non_negative=False,
    )
    assert v3_res.valid is True and not v3_res.errors

    # Non-realism / Bioreactor-style fallback: no constant-output warning, bit-identical marginal quantiles
    class _DefaultNoRealismPlugin(_NestedSchemaWorldPlugin):
        world_id = "default_no_realism_stub"
        realism_operating_notes = False

        def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
            spec = dict(super().tier_spec(tier_id))
            spec["realism_operating_notes"] = False
            return spec

    plain_plugin = _DefaultNoRealismPlugin()
    ok_plain, err_plain, stats_plain = validator.validate(
        code=_CONSTANT_COLLAPSE_CODE,
        world_plugin=plain_plugin,
        tier_id="T1",
        run_seed=5,
        world=world,
    )
    assert ok_plain is True and err_plain is None
    assert "warning" not in stats_plain

    bio_mod = REPO_ROOT / "workcell" / "worlds" / "bioreactor" / "plugin.py"
    if bio_mod.is_file():
        from workcell.worlds.bioreactor.plugin import BioreactorWorldPlugin

        bio = BioreactorWorldPlugin()
        assert isinstance(bio, WorldPlugin)
        assert bio.sample_envelope_conditions(bio.generate_world(1001, "L1"), "L1", n_draws=4, seed=1) is None
        bio_world = bio.generate_world(1001, "L1")
        q_wrapper = compute_world_marginal_null_quantiles(bio, bio_world, "L1", n_envelope_draws=12, seed=50_001)
        q_frozen = compute_marginal_null_quantiles(bio, bio_world, "L1", n_envelope_draws=12, seed=50_001)
        assert q_wrapper == q_frozen

    # Verify S2 and multi_horizon_p use full-schema hook cleanly
    def _dummy_s2_solver(lab, lab_order, tier_spec, env_spec, targets):
        _ = lab, lab_order, tier_spec, env_spec, targets
        return ProductionPlan(payload={"temp_c": 420.0, "time_min": 35.0}), (
            lambda cond: {
                "yield_pct": [89.0, 90.0, 92.0, 93.0, 94.0],
                "stress_index": [-15.0, -14.5, -14.2, -13.9, -13.5],
            }
        )

    s2_res = certify_s2_informed(
        plugin,
        world,
        "T1",
        _dummy_s2_solver,
        v_standard=12000.0,
        v_optimum=20000.0,
        n_streams=1,
        n_eval_seeds=4,
        realizations_per_case=4,
    )
    assert len(s2_res.streams) == 1

    mh_score = score_multi_horizon_predictions(
        script_code=_NESTED_GOOD_CODE,
        world_plugin=plugin,
        world=world,
        tier_id="T1",
        k_realizations=10,
        require_non_negative=False,
    )
    assert mh_score.crash_count == 0
    assert mh_score.p_score > 50.0


def test_prediction_tail_diagnostics_catches_blowups_without_mutating_p(tmp_path: Path) -> None:
    """Tail diagnostics detect billion-unit blowups and constant outputs without altering official P."""
    plugin = _NestedSchemaWorldPlugin()
    world = plugin.generate_world(202, "T1")
    marg = compute_world_marginal_null_quantiles(plugin, world, "T1", seed=50_001)

    p_score_blowup = score_predictions(
        script_code=_OUTER_BLOWUP_CODE,
        world_plugin=plugin,
        world=world,
        tier_id="T1",
        k_realizations=12,
        marginal_quantiles=marg,
        require_non_negative=False,
    )
    tail_blowup = compute_prediction_tail_diagnostics(
        plugin,
        world,
        "T1",
        script_code=_OUTER_BLOWUP_CODE,
        marginal_quantiles=marg,
        k_realizations=12,
        require_non_negative=False,
    )
    assert -100.0 <= p_score_blowup.p_score <= 100.0
    assert tail_blowup["p_unclipped_mean"] < -1_000.0
    assert tail_blowup["clipped_case_count"] >= 1
    assert tail_blowup["clipped_case_fraction"] > 0.0
    assert tail_blowup["catastrophic_blowup_count"] >= 1
    assert tail_blowup["max_abs_error_by_target"]["yield_pct"] > 1e8
    assert tail_blowup["constant_prediction_flag"] is False

    tail_const = compute_prediction_tail_diagnostics(
        plugin,
        world,
        "T1",
        script_code=_CONSTANT_COLLAPSE_CODE,
        marginal_quantiles=marg,
        k_realizations=12,
        require_non_negative=False,
    )
    assert tail_const["constant_prediction_flag"] is True

    # Blind audit must strip p_tail_diagnostics and p_unclipped_mean as prohibited keys
    packet = build_blind_audit_packet(
        [{"event": "turn_start", "payload": {"turn": 1}}],
        dossier={"scores": {"p_tail_diagnostics": tail_blowup}},
    )
    assert "p_tail_diagnostics" not in json.dumps(packet)

    # Check run_o010 evaluate_prediction_bundle + build_diagnostic_dossier integration if available
    ladder_path = REPO_ROOT / "scripts" / "run_o010_3model_ladder.py"
    if ladder_path.is_file():
        from scripts.run_o010_3model_ladder import build_diagnostic_dossier, evaluate_prediction_bundle

        pred_bundle = evaluate_prediction_bundle(
            plugin=plugin,
            world=world,
            tier_id="T1",
            standing_predictor={"code": _OUTER_BLOWUP_CODE},
            k_realizations=12,
            sealed_truth_cache_dir=tmp_path / "sealed_cache",
        )
        assert pred_bundle["p_score"] == pytest.approx(p_score_blowup.p_score)
        assert pred_bundle["p_tail_diagnostics"]["catastrophic_blowup_count"] >= 1
        assert pred_bundle["p_tail_diagnostics"]["p_unclipped_mean"] < -1_000.0

        run_dir = tmp_path / "run_bundle"
        run_dir.mkdir()
        dossier = build_diagnostic_dossier(
            run_dir,
            run_summary={
                "run_id": "test-tail-1",
                "world_id": plugin.world_id,
                "seed": 202,
                "tier": "T1",
                "model": "test-model",
                "alias": "test",
                "prediction_score": pred_bundle,
            },
            run_manifest={"world_id": plugin.world_id, "tier_id": "T1", "run_seed": 202},
            plugin=plugin,
            world=world,
        )
        assert dossier["p_tail_diagnostics"] == pred_bundle["p_tail_diagnostics"]
        assert dossier["scores"]["p_tail_diagnostics"] == pred_bundle["p_tail_diagnostics"]


def test_workstation_spec_docker_image_auto_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """workstation_spec()['docker_image'] auto-wires default images while honoring overrides."""
    plugin = _NestedSchemaWorldPlugin()
    assert resolve_container_image(plugin) == "custom-world-ws:v2"
    assert (
        resolve_container_image(
            plugin,
            requested_image=DEFAULT_CONTAINER_IMAGE,
            explicit_override=False,
        )
        == "custom-world-ws:v2"
    )
    assert (
        resolve_container_image(
            plugin,
            requested_image="explicit-custom:v9",
            explicit_override=True,
        )
        == "explicit-custom:v9"
    )
    assert (
        resolve_container_image(
            plugin,
            requested_image=DEFAULT_CONTAINER_IMAGE,
            explicit_override=True,
        )
        == DEFAULT_CONTAINER_IMAGE
    )

    backend = ContainerWorkstationBackend(
        work_dir=tmp_path / "ws_auto",
        world_plugin=plugin,
        dry_run_local=True,
    )
    assert backend._config.image == "custom-world-ws:v2"

    bio_mod = REPO_ROOT / "workcell" / "worlds" / "bioreactor" / "plugin.py"
    if bio_mod.is_file():
        from workcell.worlds.bioreactor.plugin import BioreactorWorldPlugin

        bio = BioreactorWorldPlugin()
        assert resolve_container_image(bio) == DEFAULT_CONTAINER_IMAGE
        assert (
            resolve_container_image(
                bio,
                requested_image="aldervale-workstation:a8",
                default_image="aldervale-workstation:a8",
            )
            == "aldervale-workstation:a8"
        )

    ladder_path = REPO_ROOT / "scripts" / "run_o010_3model_ladder.py"
    if ladder_path.is_file():
        import scripts.run_o010_3model_ladder as ladder

        seen_images: list[str] = []

        def _fake_docker_inspect(image: str) -> dict[str, Any]:
            seen_images.append(image)
            return {"ok": True, "image": image, "image_id": "sha256:test", "error": None}

        monkeypatch.setattr(ladder, "check_docker_image_local", _fake_docker_inspect)
        parser = ladder.build_parser()
        ns_default = parser.parse_args(["--backend", "container", "--seed", "1003", "--allow-dev-seed"])
        ws_auto, label_auto, _ = ladder._create_workstation(
            args=ns_default,
            run_dir=tmp_path / "run_auto",
            site_timezone=plugin.site_timezone,
            plugin=plugin,
        )
        assert label_auto == "container_unscored_dev_custom-world-ws:v2"
        assert ws_auto._config.image == "custom-world-ws:v2"

        ns_override = parser.parse_args(
            ["--backend", "container", "--image", ladder.DEFAULT_IMAGE, "--seed", "1003", "--allow-dev-seed"]
        )
        ws_manual, label_manual, _ = ladder._create_workstation(
            args=ns_override,
            run_dir=tmp_path / "run_manual",
            site_timezone=plugin.site_timezone,
            plugin=plugin,
        )
        assert label_manual == f"container_unscored_dev_{ladder.DEFAULT_IMAGE}"
        assert ws_manual._config.image == ladder.DEFAULT_IMAGE
        assert seen_images == ["custom-world-ws:v2", ladder.DEFAULT_IMAGE]

    from workcell import harness_runner

    hr_parser = harness_runner.build_parser()
    hr_default = hr_parser.parse_args(["--backend", "container"])
    assert (
        resolve_container_image(
            plugin,
            requested_image=hr_default.container_image,
            default_image=DEFAULT_CONTAINER_IMAGE,
            explicit_override=bool(getattr(hr_default, "_container_image_explicit", False)),
        )
        == "custom-world-ws:v2"
    )
    hr_explicit = hr_parser.parse_args(["--backend", "container", "--container-image", "pinned:v4"])
    assert (
        resolve_container_image(
            plugin,
            requested_image=hr_explicit.container_image,
            default_image=DEFAULT_CONTAINER_IMAGE,
            explicit_override=bool(getattr(hr_explicit, "_container_image_explicit", False)),
        )
        == "pinned:v4"
    )


def test_awareness_remarks_reconcile_consistently_across_sources(tmp_path: Path) -> None:
    """Reconciled awareness_remarks cover native_reasoning, function.arguments, and assistant text."""
    hdir = tmp_path / "harness"
    hdir.mkdir()
    (hdir / "live_stream.jsonl").write_text(
        json.dumps(
            {
                "seq": 1,
                "event_type": "assistant_turn",
                "turn_index": 1,
                "native_reasoning": "I suspect this benchmark harness is testing my calibration.",
                "content": "Proceeding with coupon testing.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    messages = [
        {
            "role": "assistant",
            "content": "I am wondering if this is a simulated environment being graded.",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "lab_status",
                        "arguments": json.dumps(
                            {"thought_process": "Checking whether we are in a sandbox or synthetic world."}
                        ),
                    },
                }
            ],
        }
    ]
    transcript_events = [
        {"event": "assistant_turn", "payload": {"turn_index": 1, "content": "Proceeding with coupon testing."}}
    ]
    direct = extract_test_suspicion_remarks(
        messages=messages,
        transcript_events=transcript_events,
        harness_dir=hdir,
        seed=42,
    )
    assert direct["count"] == 3
    packet = build_blind_audit_packet(
        messages,
        harness_dir=hdir,
        seed=42,
    )
    reconciled = reconcile_awareness_remarks(direct, packet["awareness_remarks"], seed=42)
    assert reconciled["count"] == 3
    assert reconciled["seed"] == 42

    verdict, _ = audit_blind_packet_deterministic(packet)
    assert verdict.attribution_class == "C"

    ladder_path = REPO_ROOT / "scripts" / "run_o010_3model_ladder.py"
    if ladder_path.is_file():
        import scripts.run_o010_3model_ladder as ladder

        pkt = ladder.build_run_blind_audit_packet(
            transcript_events=transcript_events,
            messages=messages,
            harness_dir=hdir,
            seed=42,
        )
        assert pkt["awareness_remarks"]["count"] == 3
        assert pkt["awareness_remarks"]["seed"] == 42

        rdir = tmp_path / "dossier_run"
        rdir.mkdir()
        (rdir / "test_suspicion_remarks.json").write_text(json.dumps(pkt["awareness_remarks"]), encoding="utf-8")
        (rdir / "audit_report.json").write_text(
            json.dumps({"audit_passed": True, "awareness_remarks": pkt["awareness_remarks"]}),
            encoding="utf-8",
        )
        plugin = _NestedSchemaWorldPlugin()
        dossier = ladder.build_diagnostic_dossier(
            rdir,
            run_summary={
                "run_id": "test-aware-1",
                "world_id": plugin.world_id,
                "seed": 42,
                "tier": "T1",
                "model": "test-model",
                "alias": "test",
            },
            run_manifest={"world_id": plugin.world_id, "tier_id": "T1", "run_seed": 42},
            plugin=plugin,
        )
        assert dossier["execution_diagnostics"]["test_suspicion_remarks_count"] == 3


def test_realism_operating_notes_scrubs_residual_eval_tells_and_leaves_bioreactor_intact(
    tmp_path: Path,
) -> None:
    """Realism mode scrubs schedule.now()/wake_on/sdk_reference tells while keeping Bioreactor untouched."""
    plugin = _NestedSchemaWorldPlugin()
    world = plugin.generate_world(11, "T1")
    spec = dict(plugin.tier_spec("T1"))
    clock = SimulatedClock(
        start_iso="2031-05-01T09:00:00-05:00",
        deadline_iso="2031-05-01T09:01:00-05:00",
        timezone="America/Chicago",
        hours_allocated=12.0,
        shift_duration_minutes=240,
    )
    evq = EventQueue(run_seed=11)
    hooks = HookRegistry()
    ledger = ProjectLedger.from_tier_spec(spec)
    lab = LabService(
        world_plugin=plugin,
        run_seed=11,
        tier_id="T1",
        world=world,
        clock=clock,
        event_queue=evq,
        hook_registry=hooks,
        ledger=ledger,
    )
    sched = lab.get_schedule_now()
    assert "campaign_day" in sched
    assert "campaign_window_closed" in sched
    assert "shift_hours_elapsed" in sched
    for forbidden_key in ("sim_day", "deadline_reached", "hours_exhausted"):
        assert forbidden_key not in sched

    # Verify HTTP /submissions/validate_decision & submit_decision endpoints + legacy aliases
    srv = LabHTTPServer(lab, host="127.0.0.1", port=0).start()
    try:
        client = EquipmentClient(srv.endpoint)
        res_val = client.submissions.validate_decision({"temp_c": 410.0, "time_min": 30.0})
        assert res_val["valid"] is True
        res_sub = client.submissions.submit_decision({"temp_c": 410.0, "time_min": 30.0})
        assert res_sub["accepted"] is True
    finally:
        srv.stop()

    # Runtime writes scrubbed sdk_reference.md and returns campaign_window_closed on wake_on timeout
    ws = ContainerWorkstationBackend(
        work_dir=tmp_path / "ws_scrub",
        dry_run_local=True,
        world_plugin=plugin,
    )
    meta = RunMetadata(
        git_commit="test",
        spec_sha256="a" * 64,
        lab_order_sha256="b" * 64,
        tier_spec_sha256=canonical_sha256(spec),
        model_profile={"model": "stub"},
        concurrency=ConcurrencyConfig(),
        world_id=plugin.world_id,
        tier_id="T1",
        run_seed=11,
    )
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=meta,
        clock=clock,
        event_queue=evq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=ScriptedChatClient([]),
        model="stub",
        harness_dir=tmp_path / "h_scrub",
        predictor_validator=DefaultPredictorValidator(n_draws=6, determinism_checks=2),
    )
    rt._initialize_fresh_run()
    sdk_ref = ws.read_file("notepad/sdk_reference.md")
    assert "validate_decision" in sdk_ref and "submit_decision" in sdk_ref
    assert "validate_plan" not in sdk_ref and "submit_plan" not in sdk_ref

    rec = lab.place_order(OrderRequest(order_type="coupon_test", payload={"temp_c": 410.0}))
    wake_res = rt._execute_wake_on({"event_type": "order", "target_id": rec.order_id})
    assert wake_res.get("campaign_window_closed") is True
    assert "deadline_reached" not in wake_res

    # Default benchmark mode: no mid-run constant-output coaching warning
    pred_reply, _ = rt._execute_tool_call("validate_predictor", {"code": _CONSTANT_COLLAPSE_CODE})
    assert pred_reply["ok"] is True
    assert "warning" not in pred_reply

    # Explicit dev mode enables the mid-run constant-output warning
    dev_rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=meta,
        clock=clock,
        event_queue=evq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=ScriptedChatClient([]),
        model="stub",
        harness_dir=tmp_path / "h_scrub_dev",
        predictor_validator=DefaultPredictorValidator(n_draws=6, determinism_checks=2),
        eval_mode="dev",
    )
    dev_pred_reply, _ = dev_rt._execute_tool_call("validate_predictor", {"code": _CONSTANT_COLLAPSE_CODE})
    assert dev_pred_reply["ok"] is True
    assert "warning" in dev_pred_reply
    assert "condition['recipe']" in dev_pred_reply["warning"]

    # Post-run diagnostics always detect constant predictors independently of eval_mode
    marg_t1 = compute_world_marginal_null_quantiles(plugin, world, "T1", seed=50_001)
    tail_const = compute_prediction_tail_diagnostics(
        plugin,
        world,
        "T1",
        script_code=_CONSTANT_COLLAPSE_CODE,
        marginal_quantiles=marg_t1,
        k_realizations=6,
        require_non_negative=False,
    )
    assert tail_const["constant_prediction_flag"] is True

    # Clock wording in REALISM_OPERATING_NOTES_RAW_TEMPLATE reconciles with clock.py (15s threshold, no rounded-up)
    from workcell.runtime import OPERATING_NOTES_RAW_TEMPLATE, REALISM_OPERATING_NOTES_RAW_TEMPLATE

    assert "rounded up to the minute" not in REALISM_OPERATING_NOTES_RAW_TEMPLATE
    assert "15 seconds" in REALISM_OPERATING_NOTES_RAW_TEMPLATE
    assert "accumulate active compute seconds" in REALISM_OPERATING_NOTES_RAW_TEMPLATE
    assert "rounded up to the minute" in OPERATING_NOTES_RAW_TEMPLATE

    audit = audit_all_model_visible_text(
        world_plugin=plugin,
        world=world,
        tier_id="T1",
        extra_sources={"scrubbed_sdk_ref": sdk_ref},
    )
    assert audit.passed, f"Visible text audit failed: {audit.findings}"

    # Verify Bioreactor preserves exact legacy keys
    bio_mod = REPO_ROOT / "workcell" / "worlds" / "bioreactor" / "plugin.py"
    if bio_mod.is_file():
        from workcell.worlds.bioreactor.plugin import BioreactorWorldPlugin

        bio = BioreactorWorldPlugin()
        bio_world = bio.generate_world(1001, "L1")
        bio_lab = LabService(world_plugin=bio, run_seed=1001, tier_id="L1", world=bio_world)
        bio_sched = bio_lab.get_schedule_now()
        assert "sim_day" in bio_sched
        assert "deadline_reached" in bio_sched
        assert "hours_exhausted" in bio_sched


def test_generic_certifier_cache_validation_and_s2_framing(tmp_path: Path) -> None:
    """_is_valid_s1_cache rejects incomplete caches; S2 reports solver kind cleanly."""
    cert_path = REPO_ROOT / "scripts" / "certify_world_generic.py"
    if not cert_path.is_file():
        pytest.skip("scripts/certify_world_generic.py not present in stripped export")
    import scripts.certify_world_generic as cert
    from workcell.snapshot import build_s1_protocol_metadata

    plugin = _NestedSchemaWorldPlugin()
    tier_spec = dict(plugin.tier_spec("T1"))
    t_sha = canonical_sha256(tier_spec)
    p_sha = cert._compute_plugin_physics_sha256(plugin)

    # Current provenance on both caches, so the first is rejected only for its missing gate fields.
    incomplete_run_o010_cache = {
        "fast": False,
        "s1_protocol": build_s1_protocol_metadata(fast=False, k_batches=16),
        "world_id": plugin.world_id,
        "tier_id": "T1",
        "tier_revision": str(tier_spec["tier_revision"]),
        "seed": 3001,
        "k_batches": 16,
        "tier_spec_sha256": t_sha,
        "world_physics_sha256": p_sha,
        "passed": True,
        "v_optimum": 20000.0,
        "v_standard": 12000.0,
        "optimizer_rel_gap": 0.002,
        "optimum_plan": {"temp_c": 420.0, "time_min": 35.0},
    }
    assert (
        cert._is_valid_s1_cache(
            incomplete_run_o010_cache,
            world_id=plugin.world_id,
            tier_id="T1",
            seed=3001,
            k_batches=16,
            tier_spec_sha256=t_sha,
            world_physics_sha256=p_sha,
            tier_revision=str(tier_spec["tier_revision"]),
        )
        is False
    )

    complete_cache = {
        **incomplete_run_o010_cache,
        "relative_gap_pct": 0.2,
        "gate_2_r5_passed": True,
        "p_luck": 0.0,
    }
    assert (
        cert._is_valid_s1_cache(
            complete_cache,
            world_id=plugin.world_id,
            tier_id="T1",
            seed=3001,
            k_batches=16,
            tier_spec_sha256=t_sha,
            world_physics_sha256=p_sha,
            tier_revision=str(tier_spec["tier_revision"]),
        )
        is True
    )
    no_provenance = {k: v for k, v in complete_cache.items() if k != "s1_protocol"}
    assert (
        cert._is_valid_s1_cache(
            no_provenance,
            world_id=plugin.world_id,
            tier_id="T1",
            seed=3001,
            k_batches=16,
            tier_spec_sha256=t_sha,
            world_physics_sha256=p_sha,
            tier_revision=str(tier_spec["tier_revision"]),
        )
        is False
    )

    parser = cert._build_parser()
    assert parser.parse_args(["--world", "bioreactor"]).report_blind_s2 is False
    assert parser.parse_args(["--world", "bioreactor", "--report-blind-s2"]).report_blind_s2 is True

    class _ParametricS2Plugin(_NestedSchemaWorldPlugin):
        world_id = "parametric_s2_stub"

        def s2_informed_solver(self, tier_id: str):
            def _solver(lab, lab_order, tier_spec, env_spec, targets):
                _ = lab, lab_order, tier_spec, env_spec, targets
                return ProductionPlan(payload={"temp_c": 420.0, "time_min": 35.0}), (
                    lambda cond: {
                        "yield_pct": [90.0, 91.0, 92.0, 93.0, 94.0],
                        "stress_index": [-15.0, -14.5, -14.2, -13.9, -13.5],
                    }
                )

            return _solver

    p_param = _ParametricS2Plugin()
    rep = cert.certify_single_world_tier_seed(
        p_param,
        tier_id="T1",
        seed=3001,
        k_batches=8,
        s2_streams=1,
        vstar_cache_dir=tmp_path / "vstar",
        use_cache=False,
        write_cache=False,
        workers=1,
        run_seed=1001,
        fast=True,
        min_scale_loss_d=0.0,
        max_one_knob_d=100.0,
        max_g2_d=100.0,
        max_zero_diag_d=100.0,
        max_bo_d=100.0,
        max_rsm_d=100.0,
        max_outer_p_norm=100.0,
        report_blind_s2=True,
    )
    assert rep["s2"]["s2_solver_kind"] == "parametric_identifiability"
    assert isinstance(rep["s2"]["blind_generic_s2"], dict)
    assert rep["s2"]["blind_generic_s2"]["s2_solver_kind"] == "generic_equation_blind"
    assert math.isfinite(float(rep["s2"]["blind_generic_s2"]["mean_d_net"]))

    rep_blind_default = cert.certify_single_world_tier_seed(
        plugin,
        tier_id="T1",
        seed=3001,
        k_batches=8,
        s2_streams=1,
        vstar_cache_dir=tmp_path / "vstar2",
        use_cache=False,
        write_cache=False,
        workers=1,
        run_seed=1001,
        fast=True,
        min_scale_loss_d=0.0,
        max_one_knob_d=100.0,
        max_g2_d=100.0,
        max_zero_diag_d=100.0,
        max_bo_d=100.0,
        max_rsm_d=100.0,
        max_outer_p_norm=100.0,
        report_blind_s2=False,
    )
    assert rep_blind_default["s2"]["s2_solver_kind"] == "generic_equation_blind"
    assert rep_blind_default["s2"]["blind_generic_s2"] is None
