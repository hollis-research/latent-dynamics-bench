"""Regression tests for hardened public scoring export, 403 ECI accounting, and harness-only runner."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import sys

import pytest

import workcell.scoring as scoring_pkg
from workcell.audit import detect_transport_safety_filter_errors
from workcell.scoring import multi_horizon_p
from scripts import export_epoch_eci as eci
from scripts import run_ldb_benchmark


def test_public_scoring_reexports_hardened_forecast_runner() -> None:
    """``from workcell.scoring import score_predictions`` routes through hardened multi_horizon_p."""
    assert scoring_pkg.score_predictions is multi_horizon_p.score_multi_horizon_predictions
    assert scoring_pkg.validate_forecast_script is multi_horizon_p.validate_forecast_script_v3


def test_detect_transport_safety_filter_errors_ignores_audit_json_lines(tmp_path: Path) -> None:
    log_path = tmp_path / "supervisor_child.log"
    log_path.write_text(
        "\n".join(
            [
                '{"loss": "OpenRouter 403 Gemini blocked request content_policy_violation (recoverable)"}',
                'organon.labos.openrouter.OpenRouterStreamInterrupted: OpenRouter reported an error after starting the stream (error={"code": 403, "message": "Gemini blocked the request: OTHER", "metadata": {"error_type": "content_policy_violation"}})',
                'organon.labos.openrouter.OpenRouterStreamInterrupted: OpenRouter reported an error after starting the stream (error={"code": 403, "message": "Gemini blocked the request: OTHER", "metadata": {"error_type": "content_policy_violation"}})',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res = detect_transport_safety_filter_errors(log_path)
    assert res["transport_safety_filter_count"] == 2


def test_eci_transport_403_five_percent_threshold(tmp_path: Path) -> None:
    """Completed runs < 5% transport 403 stay eligible with count recorded; >= 5% fail eligibility."""
    runs_root = tmp_path / "runs"
    sha = eci.FROZEN_BIOREACTOR_V2_PHYSICS_SHA256

    def _make_run(name: str, model: str, seed: int, turns: int, n_403: int, stop_reason: str = "hours_exhausted") -> None:
        rd = runs_root / name
        rd.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_id": name,
            "world_id": "bioreactor",
            "tier": "L3",
            "seed": seed,
            "model": model,
            "alias": model.split("/")[-1],
            "provider_pin": "google-ai-studio/flex",
            "reasoning_effort": "high",
            "world_physics_sha256": sha,
            "tier_revision": "LDB-v2.0",
            "git_commit": "abc1234",
            "git_dirty": False,
            "stop_reason": stop_reason,
            "turns_completed": turns,
            "containment_passed": True,
            "audit_passed": True,
            "scores_voided": False,
            "total_api_cost_usd_client": 1.5,
            "decision_eval": {
                "d_recipe_score": 40.0,
                "d_net_score": 30.0,
                "d_quoted": True,
                "batch_rejection_prob": 0.05,
                "containment_passed": True,
                "scores_voided": False,
                "world_physics_sha256": sha,
                "tier_revision": "LDB-v2.0",
            },
            "prediction_score": {
                "p_score": 25.0,
                "outer_p_norm": 20.0,
                "textbook_p_norm": 30.0,
                "world_physics_sha256": sha,
                "tier_revision": "LDB-v2.0",
            },
        }
        (rd / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        if n_403 > 0:
            line = 'organon.labos.openrouter.OpenRouterStreamInterrupted: error={"code": 403, "metadata": {"error_type": "content_policy_violation"}}'
            (rd / "supervisor_child.log").write_text("\n".join([line] * n_403) + "\n", encoding="utf-8")

    # Under 5%: 2 interrupts / (100 + 2) = 1.96%
    _make_run("under-cap", "google/under-cap", 7001, turns=100, n_403=2)
    # Over 5%: 10 interrupts / (100 + 10) = 9.09%
    _make_run("over-cap", "google/over-cap", 7001, turns=100, n_403=10)

    payload = eci.build_epoch_eci_export([runs_root], pools=("sealed_leaderboard",))
    by_model = {e["model"]: e for e in payload["entries"]}

    assert by_model["google/under-cap"]["safety_filter_refusal_count"] == 2
    assert by_model["google/under-cap"]["safety_filter_triggered"] is False
    assert by_model["google/under-cap"]["official_eligible"] is True
    assert "recoverable_transport_safety_403_under_5pct" in by_model["google/under-cap"]["provenance_warnings"]

    assert by_model["google/over-cap"]["safety_filter_refusal_count"] == 10
    assert by_model["google/over-cap"]["safety_filter_triggered"] is True
    assert by_model["google/over-cap"]["official_eligible"] is False
    assert by_model["google/over-cap"]["status"] == "Failed — safety filter triggered"


def test_run_ldb_benchmark_falls_back_to_world_agnostic_harness_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In harness-only mode without scripts.run_o010_3model_ladder, fallback loads workcell.harness_runner."""
    real_import = builtins.__import__

    def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scripts" and fromlist and "run_o010_3model_ladder" in fromlist:
            raise ImportError("stripped in harness-only release")
        if name == "scripts.run_o010_3model_ladder":
            raise ImportError("stripped in harness-only release")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.delitem(sys.modules, "scripts.run_o010_3model_ladder", raising=False)
    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    runner = run_ldb_benchmark._load_ladder_runner()
    assert runner.__name__ == "workcell.harness_runner"
    parser = run_ldb_benchmark.build_parser()
    ns = parser.parse_args(["--world", "bioreactor", "--tier", "L2", "--seed", "1003", "--scripted-demo"])
    assert ns.scripted_demo is True
    assert ns.world == "bioreactor"


def test_harness_runner_scripted_demo_scan_and_standalone_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """harness_runner.py uses LabService.scan_workspace_and_transcript, seed base 100_000, allow_nonpositive_gap=True, and writes standalone JSONs."""
    from types import SimpleNamespace
    from tests.workcell.stub_world import StubWorldPlugin
    from workcell import harness_runner
    from workcell.certificates import DEFAULT_EVAL_SEED_BASE, S1BoundResult
    from workcell.types import ProductionPlan

    class _CustomRevPlugin(StubWorldPlugin):
        def tier_spec(self, tier_id: str):
            return {**super().tier_spec(tier_id), "tier_revision": "LDB-v3.5"}

    plugin = _CustomRevPlugin()
    monkeypatch.setattr(harness_runner, "list_registered_worlds", lambda: ("stub-meadowbrook",))
    monkeypatch.setattr(harness_runner, "load_world", lambda wid: plugin)

    seen_s1_eval_seeds: list[tuple[int, ...]] = []
    real_eval_decision = harness_runner.evaluate_decision_score
    seen_allow_nonpos: list[bool] = []

    def _fake_s1(*args, **kwargs):
        # Force v_optimum == v_standard to verify allow_nonpositive_gap=True prevents ValueError
        std_plan = plugin.standard_recipe(plugin.generate_world(1003, "L1"), "L1")
        return S1BoundResult(
            passed=True,
            v_optimum=100.0,
            v_optimizer_a=100.0,
            v_optimizer_b=100.0,
            v_standard=100.0,
            optimizer_rel_gap=0.0,
            eval_se_dollars=1.0,
            eval_se_d_points=1.0,
            range_to_se_ratio=25.0,
            luck_floor_fraction=0.0,
            standard_mean_batch_value=10.0,
            standard_rejection_prob=0.0,
            standard_intact_fraction_mean=0.7,
            gate_1_bound_certified=True,
            gate_2_r5_standard_positive=True,
            gate_3_luck_floor_passed=True,
            gate_4_range_passed=True,
            optimum_plan=std_plan,
            optimizer_a_plan=std_plan,
            optimizer_b_plan=std_plan,
            n_eval_seeds=int(kwargs.get("n_eval_seeds", 4)),
            n_random_plans=10,
        )

    def _spy_eval_decision(*args, **kwargs):
        seen_s1_eval_seeds.append(tuple(kwargs.get("batch_seeds") or ()))
        seen_allow_nonpos.append(bool(kwargs.get("allow_nonpositive_gap", False)))
        return real_eval_decision(*args, **kwargs)

    monkeypatch.setattr(harness_runner, "certify_s1_bound_normalized", _fake_s1)
    monkeypatch.setattr(harness_runner, "evaluate_decision_score", _spy_eval_decision)

    ns = harness_runner.build_parser().parse_args(
        [
            "--world",
            "stub-meadowbrook",
            "--tier",
            "L1",
            "--seed",
            "1003",
            "--allow-dev-seed",
            "--backend",
            "container",
            "--scripted-demo",
            "--eval-k-batches",
            "4",
            "--eval-p-realizations",
            "4",
            "--output-root",
            str(tmp_path),
        ]
    )
    summary = harness_runner.run_harness_campaign(ns)
    run_dir = tmp_path / summary["run_id"]
    assert (run_dir / "run_summary.json").is_file()
    assert (run_dir / "decision_eval.json").is_file()
    assert (run_dir / "prediction_score.json").is_file()
    assert (run_dir / "containment_report.json").is_file()
    assert summary["containment_passed"] is True
    assert summary["scores_voided"] is False
    assert summary["tier_revision"] == plugin.tier_spec("L1")["tier_revision"]
    assert seen_allow_nonpos == [True]
    assert seen_s1_eval_seeds == [tuple(DEFAULT_EVAL_SEED_BASE + i for i in range(4))]


def test_run_ldb_batch_supervised_build_run_id_multiworld() -> None:
    """build_run_id preserves bioreactor format and prefixes world slug for other worlds."""
    from scripts.run_ldb_batch_supervised import BatchRunSpec, build_run_id

    assert build_run_id(model="neon", tier="L3", seed=3001, backend="vm") == "o010-neon-l3-seed3001-vm"
    assert (
        build_run_id(model="neon", tier="L3", seed=3001, backend="vm", world="bioreactor")
        == "o010-neon-l3-seed3001-vm"
    )
    assert (
        build_run_id(model="neon", tier="L3", seed=3001, backend="vm", world="thermal_lattice", run_tag="r2")
        == "o010-thermal_lattice-neon-l3-seed3001-vm-r2"
    )
    assert (
        build_run_id(model="astra-6.2", tier="L5", seed=7001, backend="container", world="photonic_fab")
        == "o010-photonic_fab-astra-6.2-l5-seed7001-container"
    )
    spec_tl = BatchRunSpec(model="neon", tier="L3", seed=3001, world="thermal_lattice")
    assert spec_tl.run_id == "o010-thermal_lattice-neon-l3-seed3001-vm"
    spec_bio = BatchRunSpec(model="neon", tier="L3", seed=3001, world=None)
    assert spec_bio.run_id == "o010-neon-l3-seed3001-vm"


def test_certify_v3_default_seeds_and_ladder_multiworld_helpers() -> None:
    """Verify certify_v3 defaults to VAL_SEEDS, and ladder difficulty_stratum + hours_scale work multi-world."""
    repo_root = Path(__file__).resolve().parents[1]
    cert_v3_path = repo_root / "scripts" / "certify_v3_l4_l5.py"
    if cert_v3_path.is_file():
        from scripts import certify_v3_l4_l5

        assert certify_v3_l4_l5.build_parser().parse_args(["--tier", "L4"]).seeds == [3001, 3002]

    ladder_path = repo_root / "scripts" / "run_o010_3model_ladder.py"
    if not ladder_path.is_file():
        pytest.skip("scripts/run_o010_3model_ladder.py not present in stripped export")
    from scripts.run_o010_3model_ladder import _LabOrderFilteredPlugin, _infer_world_difficulty_stratum

    class _PlugWithStratum:
        def difficulty_stratum(self, world):
            return "hard"

    assert _infer_world_difficulty_stratum(object(), "L3", plugin=_PlugWithStratum()) == "hard"

    class _WorldWithMethod:
        def difficulty_stratum(self):
            return "medium"

    assert _infer_world_difficulty_stratum(_WorldWithMethod(), "L3") == "medium"

    class _FakeMultiWorldPlugin:
        def __init__(self, template: str, hours: float = 30.0) -> None:
            self._template = template
            self._hours = hours

        def tier_spec(self, tier_id: str):
            return {"hours_allocated": self._hours, "request_allowance": 200}

        def lab_order_text(self, world, tier_id: str) -> str:
            return self._template

    for raw_tpl, expected_2x in (
        ("30 hours are allocated to this project.", "60 hours are allocated to this project."),
        ("- **Your time:** `30` hours allocated (up to `6` h/day)", "- **Your time:** `60` hours allocated (up to `6` h/day)"),
        ("- **Your time:** `30` hours (`6`-hour daily shifts)", "- **Your time:** `60` hours (`6`-hour daily shifts)"),
        ("- **Allocated Time & Shifts:** `30 h` active workstation time across `5` shifts", "- **Allocated Time & Shifts:** `60 h` active workstation time across `5` shifts"),
    ):
        base = _FakeMultiWorldPlugin(raw_tpl, hours=30.0)
        assert _LabOrderFilteredPlugin(base, omit_compute_line=False, hours_scale=None).lab_order_text({}, "L3") == raw_tpl
        assert _LabOrderFilteredPlugin(base, omit_compute_line=False, hours_scale=2.0).lab_order_text({}, "L3") == expected_2x
