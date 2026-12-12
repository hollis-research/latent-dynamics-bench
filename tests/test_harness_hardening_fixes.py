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
