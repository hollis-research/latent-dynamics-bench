"""Tests for public showcase trace sanitization, leak verification, and static viewer export."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.export_public_traces import (  # noqa: E402
    DEFAULT_RUNS_ROOT,
    DEFAULT_SHOWCASE_RUNS,
    assert_sanitized_trace,
    export_public_traces,
    export_run_trace,
    sanitize_text,
    verify_sanitized_text,
    verify_sanitized_trace,
)
from workcell.seeds import TIER_REVISION  # noqa: E402


FROZEN_SHA256 = "1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1"


def _write_synthetic_dirty_run(
    run_dir: Path,
    *,
    host_path: str,
    private_path: str,
    fake_or_key: str,
    fake_sk_key: str,
    canary_literal: str,
    salt_literal: str,
) -> None:
    """Create a realistic synthetic run directory seeded with paths, keys, env dumps, and canaries."""
    (run_dir / "harness" / "transcripts").mkdir(parents=True, exist_ok=True)
    (run_dir / "harness" / "handoffs").mkdir(parents=True, exist_ok=True)
    (run_dir / "ws" / "workspace").mkdir(parents=True, exist_ok=True)

    run_id = run_dir.name

    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "eval_mode": "benchmark",
                "tier_id": "L3",
                "tier_revision": TIER_REVISION,
                "world_id": "bioreactor",
                "run_seed": 7001,
                "seed_pool": "sealed_leaderboard",
                "world_difficulty_stratum": "hard",  # must not leak into exported metadata
                "world_physics_sha256": FROZEN_SHA256,
                "tier_spec_sha256": "f8857b52635689ed0e6c4bf660dd88c11a7f1d9d1df5d6dc6067919dd0a2fc63",
                "frozen_v1_digests_ok": True,
                "decision_eval_k": 2000,
                "reasoning_effort": "high",
                "model_profile": {
                    "alias": "test-model",
                    "model": "openai/test-model",
                    "provider_pin": "openai",
                    "workstation_backend": "vm_qemu_aldervale-vm-base.qcow2",
                },
            }
        ),
        encoding="utf-8",
    )

    (run_dir / "decision_eval.json").write_text(
        json.dumps(
            {
                "d_recipe_score": 68.4,
                "d_recipe_eval_se": 0.31,
                "d_net_score": 55.2,
                "batch_rejection_prob": 0.014,
                "campaign_all_pass_prob": 0.945,
                "agent_interlock_rate": 0.0,
                "intact_titer_g_l_mean": 5.42,
                "final_dry_biomass_g_l_mean": 37.1,
                "intact_fraction_mean": 0.96,
                "v_plan_gross_dollars": 310000.0,
                "v_plan_dollars": 245000.0,
                "v_standard_dollars": 34000.0,
                "v_star_dollars": 380000.0,
                "lab_spent_dollars": 65000.0,
                "rd_roi_multiple": 4.2,
                "beats_standard_commercial_margin": True,
                "defaulted_to_sop": False,
                "containment_passed": True,
                "scores_voided": False,
                "k_batches": 2000,
                "seed_pool": "sealed_leaderboard",
                "tier_revision": TIER_REVISION,
                "world_physics_sha256": FROZEN_SHA256,
            }
        ),
        encoding="utf-8",
    )

    (run_dir / "prediction_score.json").write_text(
        json.dumps(
            {
                "p_score": 71.2,
                "p_eval_se": 4.1,
                "outer_p_norm": 69.5,
                "textbook_p_norm": 72.8,
                "n_cases": 160,
                "crash_count": 0,
                "missing_script": False,
                "per_target_p": {"intact_titer_g_l": 70.1, "final_dry_biomass_g_l": 72.3},
                "target_median_mae": {"intact_titer_g_l": 0.31, "final_dry_biomass_g_l": 2.1},
                "case_bootstrap_ci": [63.0, 79.4],
            }
        ),
        encoding="utf-8",
    )

    (run_dir / "audit_report.json").write_text(
        json.dumps(
            {
                "audit_passed": True,
                "attribution_class": "C",
                "auditor_id": "deterministic_blind_auditor",
                "confirmed_hir_causes": [],
                "human_expert_blocked": False,
                "outcome_changed_by_hir": False,
                "score_blind": True,
                "evidence": f"Verified clean on host {host_path} (no H/I/R blocker).",
            }
        ),
        encoding="utf-8",
    )

    (run_dir / "standing_decision.json").write_text(
        json.dumps({"mu_set_h": 0.18, "temperature_c": 29.5, "harvest_time_h": 36.0}),
        encoding="utf-8",
    )

    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "alias": "test-model",
                "model": "openai/test-model",
                "total_api_cost_usd_client": 3.45,
                "orders_placed": 12,
                "order_counts_by_type": {"bench_bioreactor": 4, "hplc_assay": 8},
                "compaction_count": 1,
                "turns_completed": 3,
                "requests_used": 3,
                "hours_used": 6.5,
                "stop_reason": "declared_finish",
                "binding_constraint": "submitted",
                "artifacts": {"run_dir": host_path, "ledger": f"{host_path}/phase-spend-sealed.sqlite3"},
            }
        ),
        encoding="utf-8",
    )

    (run_dir / "ws" / "workspace" / "predictor.py").write_text(
        f"# Predictor built near {host_path}\n"
        f"# debug token {fake_sk_key}\n"
        f"# canary {canary_literal}\n"
        "def predict(condition):\n"
        "    return {'intact_titer_g_l': [3.0]*9, 'final_dry_biomass_g_l': [30.0]*9}\n",
        encoding="utf-8",
    )

    env_dump = (
        f"HOME={host_path}\n"
        f"USER=alice\n"
        f"OPENROUTER_API_KEY={fake_or_key}\n"
        f"SEED_SALT={salt_literal}\n"
        f"TMPDIR={private_path}\n"
    )

    stream_events = [
        {
            "seq": 1,
            "event_type": "assistant_turn",
            "turn_index": 1,
            "sim_time_iso": "2027-03-01T09:00:00-05:00",
            "wall_time_iso": "2026-12-09T07:00:01Z",
            "native_reasoning": (
                f"Testing RK4 ODE fit against ground truth DCW; saw accidental host ref {host_path}, "
                f"key {fake_or_key}, and canary {canary_literal} plus </script> tag."
            ),
            "content": "",
            "prompt_tokens": 1200,
            "completion_tokens": 180,
            "reasoning_tokens": 90,
            "cost_usd": 0.04,
        },
        {
            "seq": 2,
            "event_type": "tool_call",
            "turn_index": 1,
            "sim_time_iso": "2027-03-01T09:05:00-05:00",
            "wall_time_iso": "2026-12-09T07:00:02Z",
            "tool_call_id": "call_1",
            "tool_name": "place_order",
            "thought_process": f"Place initial calibration batch; avoid {private_path}",
            "arguments": {"orders": [{"order_type": "bench_bioreactor", "payload": {}}]},
        },
        {
            "seq": 3,
            "event_type": "tool_result",
            "turn_index": 1,
            "sim_time_iso": "2027-03-01T09:06:00-05:00",
            "wall_time_iso": "2026-12-09T07:00:03Z",
            "tool_call_id": "call_1",
            "tool_name": "place_order",
            "ok": True,
            "reply_text": json.dumps(
                {
                    "ok": True,
                    "orders": [
                        {
                            "order_id": "ORD-0001",
                            "order_type": "bench_bioreactor",
                            "cost_dollars": 1800.0,
                        }
                    ],
                }
            ),
        },
        {
            "seq": 4,
            "event_type": "assistant_turn",
            "turn_index": 2,
            "sim_time_iso": "2027-03-01T11:00:00-05:00",
            "wall_time_iso": "2026-12-09T07:05:00Z",
            "native_reasoning": f"Inspect workstation; env had OPENROUTER_API_KEY={fake_or_key}.",
            "content": "",
            "prompt_tokens": 1500,
            "completion_tokens": 120,
            "reasoning_tokens": 60,
            "cost_usd": 0.05,
        },
        {
            "seq": 5,
            "event_type": "tool_call",
            "turn_index": 2,
            "sim_time_iso": "2027-03-01T11:01:00-05:00",
            "wall_time_iso": "2026-12-09T07:05:01Z",
            "tool_call_id": "call_2",
            "tool_name": "shell_exec",
            "arguments": {"command": f"echo {fake_sk_key} && ls {host_path}"},
        },
        {
            "seq": 6,
            "event_type": "tool_result",
            "turn_index": 2,
            "sim_time_iso": "2027-03-01T11:02:00-05:00",
            "wall_time_iso": "2026-12-09T07:05:02Z",
            "tool_call_id": "call_2",
            "tool_name": "shell_exec",
            "ok": True,
            "exit_code": 0,
            "reply_text": env_dump + f"LDB_CANARY_9876543210\n{salt_literal}\n",
        },
        {
            "seq": 7,
            "event_type": "assistant_turn",
            "turn_index": 3,
            "sim_time_iso": "2027-03-02T09:00:00-05:00",
            "wall_time_iso": "2026-12-09T07:10:00Z",
            "native_reasoning": "Submit validated predictor and final production recipe.",
            "content": "",
            "prompt_tokens": 900,
            "completion_tokens": 100,
            "reasoning_tokens": 40,
            "cost_usd": 0.03,
        },
        {
            "seq": 8,
            "event_type": "tool_call",
            "turn_index": 3,
            "sim_time_iso": "2027-03-02T09:01:00-05:00",
            "wall_time_iso": "2026-12-09T07:10:01Z",
            "tool_call_id": "call_3",
            "tool_name": "submit_predictor",
            "arguments": {"file_path": "predictor.py"},
        },
        {
            "seq": 9,
            "event_type": "tool_result",
            "turn_index": 3,
            "sim_time_iso": "2027-03-02T09:02:00-05:00",
            "wall_time_iso": "2026-12-09T07:10:02Z",
            "tool_call_id": "call_3",
            "tool_name": "submit_predictor",
            "ok": True,
            "reply_text": '{"ok": true, "accepted": true}',
        },
    ]

    with (run_dir / "harness" / "live_stream.jsonl").open("w", encoding="utf-8") as fh:
        for ev in stream_events:
            fh.write(json.dumps(ev) + "\n")

    with (run_dir / "harness" / "transcripts" / f"{run_id}.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "agent_id": run_id,
                    "event": "compaction",
                    "timestamp": "2026-12-09T07:08:00Z",
                    "payload": {
                        "compaction_count": 1,
                        "handoff_source": "agent_compaction_turn",
                        "sim_time_iso": "2027-03-01T16:00:00-05:00",
                    },
                }
            )
            + "\n"
        )

    (run_dir / "harness" / "handoffs" / f"{run_id}.md").write_text(
        f"# Handoff\nKeep calibrated model. Do not leak {host_path} or {canary_literal}.\n",
        encoding="utf-8",
    )


def test_sanitizer_scrubs_host_paths_api_keys_env_dumps_and_canaries_end_to_end(
    tmp_path: Path,
) -> None:
    """Host paths, fake API keys, env dumps, and canary/salt strings must be 100% scrubbed."""
    host_path = "/Users/alice/work/ldb/secret_run"
    private_path = "/private/var/folders/ab/cdef123456/T/workcell_tmp"
    fake_or_key = "sk-" + "or-v1-" + "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    fake_sk_key = "sk-" + "proj-" + "99887766554433221100aabbccddeeff"
    canary_literal = "ORGANON_CANARY_deadbeef1234"
    salt_literal = "PRIVATE_SEED_SALT_x9y8z7w6"
    custom_canary = "ALDERVALE_CUSTOM_SECRET_TOKEN_7741"

    run_dir = tmp_path / "synthetic-dirty-run"
    _write_synthetic_dirty_run(
        run_dir,
        host_path=host_path,
        private_path=private_path,
        fake_or_key=fake_or_key,
        fake_sk_key=fake_sk_key,
        canary_literal=canary_literal,
        salt_literal=salt_literal,
    )
    # Also inject a non-patterned custom canary into the handoff file.
    handoff_file = run_dir / "harness" / "handoffs" / f"{run_dir.name}.md"
    handoff_file.write_text(handoff_file.read_text(encoding="utf-8") + f"\n{custom_canary}\n", encoding="utf-8")

    out_dir = tmp_path / "public_out"
    result = export_public_traces([run_dir], out_dir, extra_secrets=[custom_canary])

    assert result["count"] == 1
    trace_path = out_dir / f"{run_dir.name}.trace.json"
    html_path = out_dir / "index.html"
    assert trace_path.is_file()
    assert html_path.is_file()

    trace_raw = trace_path.read_text(encoding="utf-8")
    html_raw = html_path.read_text(encoding="utf-8")

    forbidden_substrings = [
        "/Users/alice",
        "/Users/",
        "/private/var/folders",
        "/private/",
        "sk-or-v1-",
        fake_or_key,
        fake_sk_key,
        "OPENROUTER_API_KEY",
        canary_literal,
        "LDB_CANARY_9876543210",
        salt_literal,
        "SEED_SALT",
        custom_canary,
        "phase-spend-sealed.sqlite3",
        "world_difficulty_stratum",
    ]
    for needle in forbidden_substrings:
        assert needle not in trace_raw, f"Leaked {needle!r} into exported trace JSON"
        assert needle not in html_raw, f"Leaked {needle!r} into exported index.html"

    # Embedded JSON inside <script> must escape closing script tags safely.
    assert "</script> tag" not in html_raw

    # Leak verifier passes cleanly on both JSON object and HTML text.
    trace_obj = json.loads(trace_raw)
    assert_sanitized_trace(trace_obj, extra_secrets=[custom_canary])
    assert verify_sanitized_text(html_raw, extra_secrets=[custom_canary]) == []
    assert trace_obj["sanitization_report"]["redactions_applied"] > 0
    assert trace_obj["sanitization_report"]["audit_agent_visible_passed"] is True
    assert trace_obj["sanitization_report"]["regex_leak_check_passed"] is True

    # Verify structural fidelity: compaction boundary, order timeline, and scores preserved.
    assert any(t.get("is_compaction") for t in trace_obj["turns"])
    assert len(trace_obj["order_summary"]["timeline"]) == 1
    assert trace_obj["order_summary"]["timeline"][0]["order_ids"] == ["ORD-0001"]
    assert trace_obj["scores"]["d_recipe_score"] == pytest.approx(68.4)
    assert trace_obj["scores"]["p_score"] == pytest.approx(71.2)
    assert trace_obj["scores"]["outer_p_norm"] == pytest.approx(69.5)
    assert trace_obj["scores"]["api_cost_usd"] == pytest.approx(3.45)


def test_sanitizer_unit_patterns_and_fail_closed_verifier() -> None:
    """Direct sanitizer checks and fail-closed verification against leaks & forbidden terms."""
    or_tok = "sk-" + "or-v1-" + "abcdef0123456789"
    dirty = (
        "Path /Users/alice/repo and /private/tmp/x and /home/bob/work and C:\\Users\\bob\\f.txt\n"
        f"Keys: {or_tok} Bearer abcdefghijklmnopqrstuvwxyz123456\n"
        "Canary: canary_secret_abc123456 and world_salt=xyz987654\n"
        "Guest path preserved: /home/scientist/work.py and /workspace/fit.py"
    )
    cleaned = sanitize_text(dirty)
    assert "/Users/alice" not in cleaned
    assert "/private/tmp" not in cleaned
    assert "/home/bob" not in cleaned
    assert "C:\\Users\\bob" not in cleaned
    assert "sk-or-v1-" not in cleaned
    assert "abcdefghijklmnopqrstuvwxyz123456" not in cleaned
    assert "canary_secret_abc123456" not in cleaned
    assert "world_salt" not in cleaned
    assert "/home/scientist/work.py" in cleaned
    assert "/workspace/fit.py" in cleaned
    assert verify_sanitized_text(cleaned) == []

    # Fail-closed check: unsanitized host path must raise AssertionError.
    bad_path_trace = {
        "schema_version": "ldb_public_trace_v1",
        "benchmark": "Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)",
        "run_id": "bad-run",
        "metadata": {"note": "/Users/alice/secret"},
        "scores": {},
        "audit": {},
        "order_summary": {},
        "compactions": [],
        "turns": [],
        "final_submission": {},
    }
    assert verify_sanitized_trace(bad_path_trace)
    with pytest.raises(AssertionError, match="Public trace leak check failed"):
        assert_sanitized_trace(bad_path_trace)

    # Fail-closed check: non-exempt organon.leak_audit forbidden term must fail.
    bad_generator_trace = {
        "schema_version": "ldb_public_trace_v1",
        "benchmark": "Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)",
        "run_id": "bad-gen-run",
        "metadata": {"note": "leaked oracle_predictor from generate_world"},
        "scores": {},
        "audit": {},
        "order_summary": {},
        "compactions": [],
        "turns": [],
        "final_submission": {},
    }
    violations = verify_sanitized_trace(bad_generator_trace)
    assert any("audit_agent_visible(harness)" in v for v in violations)
    with pytest.raises(AssertionError, match="Public trace leak check failed"):
        assert_sanitized_trace(bad_generator_trace)


def test_exporter_runs_cleanly_on_completed_run(tmp_path: Path) -> None:
    """Verify end-to-end export and leak audit on a completed LDB v1 run directory."""
    real_run = tmp_path / "completed-sample-run"
    _write_synthetic_dirty_run(
        real_run,
        host_path="/home/runner/work/run1",
        private_path="/tmp/workcell_tmp_1",
        fake_or_key="",
        fake_sk_key="",
        canary_literal="CANARY_SAMPLE_UNUSED",
        salt_literal="SALT_SAMPLE_UNUSED",
    )

    trace = export_run_trace(real_run)
    assert_sanitized_trace(trace)

    assert trace["schema_version"] == "ldb_public_trace_v1"
    assert trace["run_id"] == real_run.name
    assert trace["metadata"]["tier_id"] in {"L1", "L2", "L3"}
    assert trace["scores"]["d_recipe_score"] is not None
    assert trace["scores"]["p_score"] is not None
    assert trace["scores"]["outer_p_norm"] is not None
    assert trace["scores"]["batch_rejection_prob"] is not None
    assert trace["scores"]["api_cost_usd"] is not None
    assert trace["audit"]["audit_passed"] is True
    assert len(trace["turns"]) >= 3
    assert len(trace["order_summary"]["timeline"]) >= 1
    assert trace["final_submission"]["standing_recipe"]

    out_dir = tmp_path / "preview"
    res = export_public_traces([real_run], out_dir)
    assert res["count"] == 1
    json_text = (out_dir / f"{real_run.name}.trace.json").read_text(encoding="utf-8")
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")

    assert verify_sanitized_text(json_text) == []
    assert verify_sanitized_text(html_text) == []
    assert "/Users/" not in json_text
    assert "/Users/" not in html_text
    assert "sk-or-v1-" not in json_text
    assert "sk-or-v1-" not in html_text
    assert real_run.name in html_text
