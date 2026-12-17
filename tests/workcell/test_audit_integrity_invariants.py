"""Regression invariants for run eligibility, snapshot identity, retired seeds, and spend ledger hygiene."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest

from organon.labos.anthropic_direct import DEFAULT_POOL_LIMIT_USD, AnthropicDirectLedger
import scripts.bootstrap_leaderboard_stats as bls
import scripts.export_epoch_eci as eci
import scripts.run_ldb_batch_supervised as supervisor
from tests.workcell.stub_world import StubWorldPlugin
from workcell.canonical import canonical_sha256
from workcell.clock import BusinessCalendar, SimulatedClock
from workcell.events import EventQueue, HookRegistry
from workcell.lab_service import InMemoryLabLedger, LabService
from workcell.runtime import COMPACTION_TRIGGER_TOKENS, WorkcellRuntime
from workcell.seeds import (
    RETIRED_PUBLIC_TRACE_SEEDS,
    compute_world_physics_sha256,
    enforce_seed_pool_policy,
)
from workcell.snapshot import (
    EVALUATION_MANIFEST_FIELDS,
    EXPERIMENTAL_PROTOCOL_FIELDS,
    GoldCertificationError,
    SnapshotError,
    compute_evaluation_manifest_sha256,
    compute_expected_evaluation_manifest,
    compute_experimental_protocol_sha256,
    evaluate_run_eligibility,
    load_snapshot,
    locate_gold_cert_for_cell,
    manifest_identity_mismatches,
    save_snapshot,
)
from workcell.types import ConcurrencyConfig, RunMetadata


def _write_synthetic_run_dir(
    root: Path,
    name: str,
    *,
    world_id: str = "customworld",
    tier: str = "L3",
    seed: int = 3001,
    seed_pool: str = "validation",
    alias: str = "model-alpha",
    model: str = "acme/model-alpha",
    provider_pin: str = "acme/us",
    physics_sha: str | None = None,
    d_recipe: float = 72.0,
    p_score: float = 65.0,
    audit_passed: Any = True,
    containment_passed: Any = True,
    containment_clean: Any = True,
    scores_voided: bool = False,
    stop_reason: str = "declared_finish",
    historical_replay: bool | None = None,
    include_audit_key: bool = True,
    include_containment_key: bool = True,
    include_containment_file: bool = True,
    include_decision_file: bool = True,
    include_prediction_file: bool = True,
) -> Path:
    rdir = root / name
    rdir.mkdir(parents=True, exist_ok=True)
    sha = physics_sha or ("a" * 64)
    de = {
        "world_id": world_id,
        "tier_id": tier,
        "seed_pool": seed_pool,
        "tier_revision": "LDB-v2.0",
        "world_physics_sha256": sha,
        "d_quoted": True,
        "d_recipe_score": d_recipe,
        "d_net_score": d_recipe - 4.0,
        "batch_rejection_prob": 0.02,
        "scores_voided": scores_voided,
        "containment_passed": containment_passed if include_containment_key else None,
    }
    ps = {
        "world_id": world_id,
        "tier_id": tier,
        "seed_pool": seed_pool,
        "tier_revision": "LDB-v2.0",
        "world_physics_sha256": sha,
        "p_score": p_score,
        "outer_p_norm": p_score - 5.0,
        "textbook_p_norm": p_score + 5.0,
        "scores_voided": scores_voided,
    }
    summary: dict[str, Any] = {
        "run_id": name,
        "world_id": world_id,
        "tier": tier,
        "seed": seed,
        "seed_pool": seed_pool,
        "alias": alias,
        "model": model,
        "provider_pin": provider_pin,
        "reasoning_effort": "high",
        "tier_revision": "LDB-v2.0",
        "world_physics_sha256": sha,
        "git_commit": "0" * 40,
        "git_dirty": False,
        "stop_reason": stop_reason,
        "turns_completed": 25,
        "scores_voided": scores_voided,
        "total_api_cost_usd_client": 1.25,
        "decision_eval": de,
        "prediction_score": ps,
    }
    if include_audit_key:
        summary["audit_passed"] = audit_passed
        summary["audit_report"] = {
            "attribution_class": "C" if audit_passed is True else "H",
            "audit_passed": audit_passed,
            "safety_filter_triggered": False,
        }
    if include_containment_key:
        summary["containment_passed"] = containment_passed
    if include_containment_file:
        summary["containment"] = {"clean": containment_clean}
        (rdir / "containment_report.json").write_text(
            json.dumps({"clean": containment_clean}),
            encoding="utf-8",
        )
    if historical_replay is not None:
        summary["historical_replay"] = historical_replay

    (rdir / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if include_decision_file:
        (rdir / "decision_eval.json").write_text(json.dumps(de), encoding="utf-8")
    if include_prediction_file:
        (rdir / "prediction_score.json").write_text(json.dumps(ps), encoding="utf-8")
    return rdir


def _build_stub_runtime_stack(tmp_path: Path, *, tier_id: str = "L1", seed: int = 3001) -> dict[str, Any]:
    plugin = StubWorldPlugin()
    world = plugin.generate_world(seed, tier_id)
    tier_spec = dict(plugin.tier_spec(tier_id))
    start_iso = str(tier_spec["start_iso"])
    deadline_iso = (
        datetime.fromisoformat(start_iso) + timedelta(days=int(tier_spec["deadline_days"]))
    ).isoformat()
    clock = SimulatedClock(
        start_iso=start_iso,
        deadline_iso=deadline_iso,
        timezone=plugin.site_timezone,
        hours_allocated=float(tier_spec["hours_allocated"]),
    )
    eq = EventQueue(run_seed=seed)
    hooks = HookRegistry()
    ledger = InMemoryLabLedger.from_tier_spec(tier_spec)
    cal = BusinessCalendar(timezone=plugin.site_timezone, holidays_fn=plugin.public_holidays)
    lab = LabService(
        world_plugin=plugin,
        run_seed=seed,
        tier_id=tier_id,
        world=world,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        business_calendar=cal,
    )
    stub_phys_sha = compute_world_physics_sha256(Path(inspect.getfile(type(plugin))).resolve().parent)
    meta = RunMetadata(
        git_commit="abc123",
        spec_sha256="spec-sha",
        lab_order_sha256="order-sha",
        tier_spec_sha256=canonical_sha256(tier_spec),
        model_profile={
            "alias": "stub-model",
            "model": "acme/stub-model",
            "provider_pin": "acme/us",
            "transport": "openrouter",
            "reasoning_effort": "high",
            "backend": "vm",
        },
        concurrency=ConcurrencyConfig(),
        world_id=plugin.world_id,
        tier_id=tier_id,
        run_seed=seed,
        is_development_world=False,
        tier_revision="LDB-v2.0",
        world_physics_sha256=stub_phys_sha,
        seed_pool="validation",
    )
    return {
        "plugin": plugin,
        "world": world,
        "tier_spec": tier_spec,
        "clock": clock,
        "eq": eq,
        "hooks": hooks,
        "ledger": ledger,
        "lab": lab,
        "meta": meta,
        "harness_dir": tmp_path / "harness",
    }


class _DummyWorkstation:
    backend_kind = "dummy"

    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def snapshot(self, dest_dir: Path) -> dict[str, Any]:
        (dest_dir / "state.json").write_text(json.dumps(self.files), encoding="utf-8")
        return {"files": dict(self.files)}

    def restore(self, snapshot_dir: Path, metadata: dict[str, Any]) -> None:
        self.files = dict(metadata.get("files") or {})


# ---------------------------------------------------------------------------
# 1. Single authoritative run eligibility gate
# ---------------------------------------------------------------------------


def test_evaluate_run_eligibility_affirmative_requirements_and_consumers(tmp_path: Path) -> None:
    """Only runs with affirmative audit_passed=True and containment_passed=True are completed_clean & scorable."""
    sha = "d" * 64

    # Positive control: clean run with affirmative True flags
    clean_dir = _write_synthetic_run_dir(
        tmp_path / "clean",
        "clean-s3001",
        seed=3001,
        physics_sha=sha,
        d_recipe=80.0,
        p_score=70.0,
    )
    elig_clean = evaluate_run_eligibility(clean_dir, require_standalone_artifacts=True)
    assert elig_clean.audit_passed is True
    assert elig_clean.containment_passed is True
    assert elig_clean.scores_voided is False
    assert elig_clean.infrastructure_incident is False
    assert elig_clean.historical_replay is False
    assert elig_clean.completed_clean is True
    assert elig_clean.scorable is True
    assert elig_clean.reasons == ()
    assert supervisor.is_run_completed(clean_dir) is True

    # Positive control: containment_passed omitted in summary falls back to containment_report.clean is True
    fallback_cont = _write_synthetic_run_dir(
        tmp_path / "fallback",
        "fallback-s3002",
        seed=3002,
        physics_sha=sha,
        include_containment_key=False,
        include_containment_file=True,
        containment_clean=True,
    )
    elig_fb = evaluate_run_eligibility(fallback_cont, require_standalone_artifacts=True)
    assert elig_fb.containment_passed is True
    assert elig_fb.completed_clean is True
    assert supervisor.is_run_completed(fallback_cont) is True

    # Hand-written expected truth table covering finished vs scorable split:
    # (label, write_kwargs, extra_audit_report_text, exp_finished, exp_audit_passed, exp_scorable, exp_reason_substr)
    matrix = [
        ("audit_false_declared_finish", dict(audit_passed=False, stop_reason="declared_finish"), None, True, False, False, "audit_failed"),
        ("audit_missing", dict(include_audit_key=False), None, True, False, False, "audit_not_passed"),
        ("audit_null", dict(audit_passed=None), None, True, False, False, "audit_not_passed"),
        ("audit_string_true", dict(audit_passed="true"), None, True, False, False, "audit_not_passed"),
        ("audit_int_one", dict(audit_passed=1), None, True, False, False, "audit_not_passed"),
        ("audit_report_file_disagrees", dict(audit_passed=True), json.dumps({"audit_passed": False}), True, False, False, "audit_failed"),
        ("audit_report_file_det_false", dict(audit_passed=True), json.dumps({"audit_passed": True, "deterministic_audit_passed": False}), True, False, False, "audit_failed"),
        ("audit_report_file_corrupt", dict(audit_passed=True), "{not-valid-json", True, False, False, "invalid_audit_report"),
        ("containment_missing_everywhere", dict(include_containment_key=False, include_containment_file=False), None, True, True, False, "containment_not_passed"),
        ("containment_false", dict(containment_passed=False, containment_clean=False), None, True, True, False, "containment_failed"),
        ("infra_incident_with_audit_true", dict(audit_passed=True, containment_passed=True, stop_reason="infrastructure_incident"), None, False, True, False, "infrastructure_incident"),
        ("scores_voided", dict(scores_voided=True), None, True, True, False, "scores_voided"),
        ("missing_prediction_json", dict(include_prediction_file=False), None, False, True, False, "missing_or_invalid_prediction_score"),
        ("valid_control_with_audit_report", dict(audit_passed=True, containment_passed=True), json.dumps({"audit_passed": True, "deterministic_audit_passed": True}), True, True, True, None),
    ]
    for label, kwargs, ar_text, exp_finished, exp_audit, exp_scorable, exp_reason in matrix:
        case_dir = _write_synthetic_run_dir(tmp_path / "matrix", label, seed=3003, physics_sha=sha, **kwargs)
        if ar_text is not None:
            (case_dir / "audit_report.json").write_text(ar_text, encoding="utf-8")
        elig = evaluate_run_eligibility(case_dir, require_standalone_artifacts=True)
        assert elig.finished is exp_finished, f"{label}: finished={elig.finished} != {exp_finished}"
        assert elig.audit_passed is exp_audit, f"{label}: audit_passed={elig.audit_passed} != {exp_audit}"
        assert elig.scorable is exp_scorable, f"{label}: scorable={elig.scorable} != {exp_scorable}"
        assert supervisor.is_run_completed(case_dir) is exp_finished, f"{label}: is_run_completed mismatch"
        if exp_reason is None:
            assert elig.reasons == (), f"{label}: unexpected reasons {elig.reasons}"
        else:
            assert exp_reason in elig.reasons, f"{label}: expected {exp_reason!r} in {elig.reasons}"

    # Stats & ECI reject failed-audit runs (even with 3 distinct seeds and declared_finish!)
    failed_cohort = tmp_path / "failed_cohort"
    for seed in (3001, 3002, 3003):
        _write_synthetic_run_dir(
            failed_cohort,
            f"alpha-l3-s{seed}",
            seed=seed,
            physics_sha=sha,
            d_recipe=91.0,
            p_score=84.0,
            audit_passed=False,
            containment_passed=True,
            scores_voided=False,
            stop_reason="declared_finish",
        )

    bls_rep = bls.analyze_cohort(
        failed_cohort,
        world_id="customworld",
        tier="L3",
        bootstrap_reps=50,
    )
    assert bls_rep["metadata"]["n_runs_included"] == 0
    assert bls_rep["metadata"]["n_runs_excluded_failed_audit"] == 3
    assert bls_rep["metadata"]["official_eligible"] is False
    assert bls_rep["model_summary"] == {}
    assert len(bls_rep["excluded_failed_audit_runs"]) == 3

    eci_rep = eci.build_epoch_eci_export(
        [failed_cohort],
        world_id="customworld",
        tiers=("L3",),
        pools=("validation",),
        frozen_physics_sha256=sha,
    )
    assert len(eci_rep["entries"]) == 1
    entry = eci_rep["entries"][0]
    assert entry["n_runs"] == 3
    assert entry["n_scorable_runs"] == 0
    assert entry["n_failed_audit_runs"] == 3
    assert entry["D_recipe"]["native"]["mean"] is None
    assert entry["P"]["native"]["mean"] is None
    assert entry["official_eligible"] is False
    assert "audit_failed" in entry["ineligibility_reasons"]


def test_supervisor_does_not_retry_finished_audit_containment_or_refusal_runs(tmp_path: Path) -> None:
    """Finished runs that fail audit, fail containment, or are refused MUST execute exactly 1 launch (never retried)."""
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "program_id": "test",
                "ledger": str(tmp_path / "ledger.sqlite3"),
                "limit_usd": "10.00",
                "routes": {
                    "google/gemini-4-neon": {
                        "catalog": {"prompt": 0.0, "completion": 0.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    cases = [
        ("valid_clean", {"audit_passed": True, "containment_passed": True, "scores_voided": False}, True, None),
        ("audit_failed", {"audit_passed": False, "containment_passed": True, "scores_voided": False}, False, "audit_failed"),
        ("containment_failed", {"audit_passed": True, "containment_passed": False, "scores_voided": True}, False, "containment_failed"),
        (
            "provider_refusal",
            {
                "audit_passed": False,
                "containment_passed": True,
                "scores_voided": False,
                "safety_filter_triggered": True,
                "refusal_detected": True,
            },
            False,
            "refusal_detected",
        ),
    ]

    for idx, (label, summary_flags, exp_scorable, exp_reason) in enumerate(cases, start=1):
        case_root = tmp_path / label
        output_root = case_root / "runs"
        counter_file = case_root / "launch_count.txt"
        child_script = case_root / "mock_child.py"
        case_root.mkdir(parents=True, exist_ok=True)
        child_script.write_text(
            f"""import argparse, json, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tier", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--output-root", required=True)
p.add_argument("--backend", required=True)
p.add_argument("--run-tag", default="")
args, _unknown = p.parse_known_args()
cf = Path({str(counter_file)!r})
n = int(cf.read_text(encoding="utf-8")) if cf.exists() else 0
cf.write_text(str(n + 1), encoding="utf-8")
tag = f"-{{args.run_tag}}" if args.run_tag else ""
run_id = f"o010-{{args.model}}-{{args.tier.lower()}}-seed{{args.seed}}-{{args.backend}}{{tag}}"
run_dir = Path(args.output_root) / run_id
(run_dir / "harness").mkdir(parents=True, exist_ok=True)
summary = {{"run_id": run_id, "stop_reason": "declared_finish", "turns_completed": 5, **{summary_flags!r}}}
(run_dir / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
(run_dir / "decision_eval.json").write_text(json.dumps({{"d_recipe_score": 0.0}}), encoding="utf-8")
(run_dir / "prediction_score.json").write_text(json.dumps({{"p_score": 0.0}}), encoding="utf-8")
sys.exit(0)
""",
            encoding="utf-8",
        )
        spec = supervisor.BatchRunSpec(
            model="neon",
            tier="L1",
            seed=3000 + idx,
            backend="vm",
            run_tag=label,
            policy_path=policy_path,
            output_root=output_root,
            child_script=child_script,
            expected_identity_override={},
        )
        runner = supervisor.SupervisedBatchRunner(
            [spec],
            status_file=case_root / "status.json",
            max_retries=3,
            backoff_base_seconds=0.02,
            backoff_max_seconds=0.05,
            poll_interval_seconds=0.02,
            strict_identity=False,
        )
        summary = runner.run()
        launches = int(counter_file.read_text(encoding="utf-8"))
        entry = summary["runs"][0]
        assert launches == 1, f"{label}: launched {launches} times (expected 1; must never retry finished run)"
        assert entry["attempt"] == 1, f"{label}: attempt={entry['attempt']}"
        assert entry["retries_used"] == 0, f"{label}: retries_used={entry['retries_used']}"
        assert entry["status"] == "completed", f"{label}: status={entry['status']}"
        assert entry["scorable"] is exp_scorable, f"{label}: scorable={entry['scorable']}"
        if exp_reason is None:
            assert entry["ineligibility_reasons"] == []
        else:
            assert exp_reason in entry["ineligibility_reasons"], (
                f"{label}: expected {exp_reason!r} in {entry['ineligibility_reasons']}"
            )


# ---------------------------------------------------------------------------
# 2. Snapshot persona_nonce, reasoning_effort, compaction_trigger_tokens + supervisor halt
# ---------------------------------------------------------------------------


def test_snapshot_persists_nonce_effort_compaction_and_binds_digests(tmp_path: Path) -> None:
    """Changing reasoning_effort or compaction_trigger_tokens changes digests; snapshots persist and verify all three."""
    assert "reasoning_effort" in EVALUATION_MANIFEST_FIELDS
    assert "compaction_trigger_tokens" in EVALUATION_MANIFEST_FIELDS
    assert "compaction_trigger_tokens" in EXPERIMENTAL_PROTOCOL_FIELDS

    base = compute_expected_evaluation_manifest(
        world_id="stub-meadowbrook",
        world_physics_sha256="c" * 64,
        tier_id="L1",
        tier_spec_sha256="b" * 64,
        tier_revision="LDB-v2.0",
        seed=3001,
        canonical_model_alias="stub-model",
        model_id="acme/stub-model",
        provider_pin="acme/us",
        transport="openrouter",
        backend="vm",
        run_tag="tag-a",
        persona_nonce="nonce-a",
        reasoning_effort="high",
        compaction_trigger_tokens=128_000,
        hours_allocated=12.0,
        action_minutes=5,
        request_allowance=200,
        mode="benchmark",
        decision_eval_k=2000,
    )
    base_eval_sha = compute_evaluation_manifest_sha256(base)
    base_proto_sha = compute_experimental_protocol_sha256(base)

    # Changing reasoning_effort changes evaluation_manifest_sha256 while preserving shared protocol hash
    low_effort = {**base, "reasoning_effort": "low"}
    assert compute_evaluation_manifest_sha256(low_effort) != base_eval_sha
    assert compute_experimental_protocol_sha256(low_effort) == base_proto_sha
    assert manifest_identity_mismatches(base, low_effort)

    # Changing compaction_trigger_tokens changes BOTH evaluation_manifest_sha256 AND experimental_protocol_sha256
    tight_compaction = {**base, "compaction_trigger_tokens": 80_000}
    assert compute_evaluation_manifest_sha256(tight_compaction) != base_eval_sha
    assert compute_experimental_protocol_sha256(tight_compaction) != base_proto_sha
    assert manifest_identity_mismatches(base, tight_compaction)

    # Runtime capture -> load -> resume round-trips persona_nonce, reasoning_effort, and compaction_trigger_tokens
    stack = _build_stub_runtime_stack(tmp_path / "rt1")
    ws = _DummyWorkstation()
    expected_full = {
        **base,
        "world_physics_sha256": stack["meta"].world_physics_sha256,
        "tier_spec_sha256": stack["meta"].tier_spec_sha256,
        "hours_allocated": float(stack["tier_spec"]["hours_allocated"]),
        "action_minutes": int(stack["tier_spec"].get("action_minutes", 5)),
        "request_allowance": int(stack["tier_spec"].get("request_allowance", 200)),
        "compaction_trigger_tokens": 80_000,
    }
    expected_full["evaluation_manifest_sha256"] = compute_evaluation_manifest_sha256(expected_full)
    expected_full["experimental_protocol_sha256"] = compute_experimental_protocol_sha256(expected_full)

    rt = WorkcellRuntime(
        world_plugin=stack["plugin"],
        world=stack["world"],
        metadata=stack["meta"],
        clock=stack["clock"],
        event_queue=stack["eq"],
        hook_registry=stack["hooks"],
        ledger=stack["ledger"],
        lab_service=stack["lab"],
        workstation=ws,
        client=None,
        model="acme/stub-model",
        harness_dir=stack["harness_dir"],
        compaction_trigger_tokens=80_000,
        run_tag="tag-a",
        persona_nonce="nonce-a",
        reasoning_effort="high",
        evaluation_manifest_sha256=expected_full["evaluation_manifest_sha256"],
        experimental_protocol_sha256=expected_full["experimental_protocol_sha256"],
        decision_eval_k=2000,
        randomize_labels=True,
    )
    rt._turns_completed = 2
    snap_dir = tmp_path / "snap_ok"
    rt.capture_snapshot(snap_dir)

    loaded = load_snapshot(
        snap_dir,
        world_plugin=stack["plugin"],
        world=stack["world"],
        expected_identity=expected_full,
    )
    assert loaded.snapshot.persona_nonce == "nonce-a"
    assert loaded.snapshot.reasoning_effort == "high"
    assert loaded.snapshot.compaction_trigger_tokens == 80_000

    resumed = WorkcellRuntime.from_snapshot(
        loaded,
        world_plugin=stack["plugin"],
        world=stack["world"],
        workstation=_DummyWorkstation(),
        client=None,
        model="acme/stub-model",
        harness_dir=tmp_path / "rt2_harness",
        expected_identity=expected_full,
    )
    assert resumed._persona_nonce == "nonce-a"
    assert resumed._reasoning_effort == "high"
    assert resumed.compaction_trigger_tokens == 80_000

    # Negative controls: mismatching persona_nonce, reasoning_effort, or compaction_trigger_tokens MUST raise SnapshotError
    for field, bad_val in (
        ("persona_nonce", "nonce-wrong"),
        ("reasoning_effort", "low"),
        ("compaction_trigger_tokens", COMPACTION_TRIGGER_TOKENS),
    ):
        bad_expected = {**expected_full, field: bad_val}
        bad_expected["evaluation_manifest_sha256"] = compute_evaluation_manifest_sha256(bad_expected)
        with pytest.raises(SnapshotError, match=field):
            load_snapshot(snap_dir, expected_identity=bad_expected)


def test_supervisor_halts_on_incompatible_snapshot_without_launching_fresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a snapshot exists and fails identity/integrity checks, supervisor halts and launches 0 subprocesses."""
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "program_id": "test",
                "ledger": str(tmp_path / "ledger.sqlite3"),
                "limit_usd": "10.00",
                "routes": {
                    "google/gemini-4-neon": {
                        "catalog": {"prompt": 0.0, "completion": 0.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    launch_calls: list[dict[str, Any]] = []

    def _spy_launch(self: Any, state: Any, *, now_mono: float, resume_dir: Path | None) -> None:
        launch_calls.append({"run_id": state.spec.run_id, "resume_dir": resume_dir})
        state.status = "completed"

    monkeypatch.setattr(supervisor.SupervisedBatchRunner, "_launch_attempt", _spy_launch)

    # Case 1: Existing snapshot with mismatched identity -> MUST halt with status='failed', 0 launches, files preserved
    output_root_bad = tmp_path / "runs_mismatch"
    spec_bad = supervisor.BatchRunSpec(
        model="neon",
        tier="L1",
        seed=3001,
        backend="vm",
        run_tag="mismatch-check",
        persona_nonce="expected-nonce",
        policy_path=policy_path,
        output_root=output_root_bad,
        expected_identity_override={
            "world_id": "stub-meadowbrook",
            "tier_id": "L1",
            "seed": 3001,
            "persona_nonce": "expected-nonce",
            "reasoning_effort": "high",
            "compaction_trigger_tokens": 80_000,
        },
    )
    stack = _build_stub_runtime_stack(tmp_path / "snap_src")
    save_snapshot(
        spec_bad.snapshot_dir,
        metadata=stack["meta"],
        clock=stack["clock"],
        event_queue=stack["eq"],
        hook_registry=stack["hooks"],
        ledger=stack["ledger"],
        lab_service=stack["lab"],
        turns_completed=4,
        requests_used=4,
        persona_nonce="wrong-nonce",
        reasoning_effort="high",
        compaction_trigger_tokens=80_000,
    )
    sentinel = spec_bad.run_dir / "existing_artifact.txt"
    sentinel.write_text("preserve-me", encoding="utf-8")
    manifest_before = (spec_bad.snapshot_dir / "manifest.json").read_bytes()

    runner_bad = supervisor.SupervisedBatchRunner(
        [spec_bad],
        status_file=tmp_path / "status_mismatch.json",
        max_retries=2,
        poll_interval_seconds=0.02,
    )
    summary_bad = runner_bad.run()
    assert launch_calls == []
    assert summary_bad["status"] == "partial_failure"
    assert summary_bad["failed_runs"] == 1
    assert summary_bad["completed_runs"] == 0
    assert summary_bad["runs"][0]["status"] == "failed"
    assert "snapshot_identity_mismatch" in str(summary_bad["runs"][0]["last_recovery_reason"])
    assert sentinel.read_text(encoding="utf-8") == "preserve-me"
    assert (spec_bad.snapshot_dir / "manifest.json").read_bytes() == manifest_before

    # Case 2: Corrupt snapshot manifest on disk -> MUST also halt with 0 launches
    output_root_corrupt = tmp_path / "runs_corrupt"
    spec_corrupt = supervisor.BatchRunSpec(
        model="neon",
        tier="L1",
        seed=3002,
        backend="vm",
        run_tag="corrupt-check",
        policy_path=policy_path,
        output_root=output_root_corrupt,
        expected_identity_override={"world_id": "stub-meadowbrook", "tier_id": "L1", "seed": 3002},
    )
    spec_corrupt.snapshot_dir.mkdir(parents=True, exist_ok=True)
    (spec_corrupt.snapshot_dir / "manifest.json").write_text("{corrupt-json", encoding="utf-8")
    runner_corrupt = supervisor.SupervisedBatchRunner(
        [spec_corrupt],
        status_file=tmp_path / "status_corrupt.json",
        max_retries=2,
        poll_interval_seconds=0.02,
    )
    summary_corrupt = runner_corrupt.run()
    assert launch_calls == []
    assert summary_corrupt["failed_runs"] == 1
    assert "snapshot_incompatible" in str(summary_corrupt["runs"][0]["last_recovery_reason"])

    # Case 3 (positive control): NO snapshot exists on disk -> launches fresh (resume_dir=None)
    output_root_fresh = tmp_path / "runs_fresh"
    spec_fresh = supervisor.BatchRunSpec(
        model="neon",
        tier="L1",
        seed=3003,
        backend="vm",
        run_tag="fresh-check",
        policy_path=policy_path,
        output_root=output_root_fresh,
        expected_identity_override={"world_id": "stub-meadowbrook", "tier_id": "L1", "seed": 3003},
    )
    runner_fresh = supervisor.SupervisedBatchRunner(
        [spec_fresh],
        status_file=tmp_path / "status_fresh.json",
        max_retries=1,
        poll_interval_seconds=0.02,
    )
    summary_fresh = runner_fresh.run()
    assert len(launch_calls) == 1
    assert launch_calls[0]["resume_dir"] is None
    assert summary_fresh["completed_runs"] == 1


# ---------------------------------------------------------------------------
# 3. Retired public-trace seed historical-replay separation
# ---------------------------------------------------------------------------


def test_retired_seed_policy_and_historical_replay_ineligibility(tmp_path: Path) -> None:
    """Retired seed 7001 is rejected by default; historical replay tags historical_replay and blocks eligibility."""
    assert 7001 in RETIRED_PUBLIC_TRACE_SEEDS

    with pytest.raises(ValueError, match="RETIRED_PUBLIC_TRACE_SEEDS"):
        enforce_seed_pool_policy(7001, mode="benchmark")

    # Dev mode still rejects sealed seeds (including 7001)
    with pytest.raises(ValueError, match="SEALED_LEADERBOARD_SEEDS"):
        enforce_seed_pool_policy(7001, mode="dev", allow_historical_replay=True)

    # Explicit opt-in returns 'historical_replay' (never 'sealed_leaderboard')
    assert enforce_seed_pool_policy(7001, mode="benchmark", allow_historical_replay=True) == "historical_replay"
    # Active sealed seed remains 'sealed_leaderboard'
    assert enforce_seed_pool_policy(7002, mode="benchmark") == "sealed_leaderboard"

    # locate_gold_cert_for_cell rejects retired seed 7001 before loading certificates unless opted in
    with pytest.raises(GoldCertificationError, match="retired"):
        locate_gold_cert_for_cell(
            world_id="customworld",
            world_physics_sha256="e" * 64,
            tier_id="L3",
            seed=7001,
            cert_dir=tmp_path,
            allow_historical_replay=False,
        )

    # Historical replay runs with 3 seeds are refused official_eligible=True in BOTH BLS and ECI
    sha = "e" * 64
    replay_dir = tmp_path / "replay_cohort"
    for seed in (7001, 7002, 7004):
        _write_synthetic_run_dir(
            replay_dir,
            f"replay-s{seed}",
            seed=seed,
            seed_pool="historical_replay",
            physics_sha=sha,
            historical_replay=True,
        )

    bls_rep = bls.analyze_cohort(replay_dir, world_id="customworld", tier="L3", bootstrap_reps=50)
    assert bls_rep["metadata"]["n_runs_included"] == 3
    assert bls_rep["metadata"]["historical_replay_present"] is True
    assert bls_rep["metadata"]["official_eligible"] is False
    assert bls_rep["model_summary"]["model-alpha"]["official_eligible"] is False
    assert "historical_replay" in bls_rep["model_summary"]["model-alpha"]["ineligibility_reasons"]

    # Default ECI pools=("validation", "sealed_leaderboard") exclude historical_replay completely
    eci_default = eci.build_epoch_eci_export(
        [replay_dir],
        world_id="customworld",
        tiers=("L3",),
        frozen_physics_sha256=sha,
    )
    assert eci_default["entries"] == []

    # Even if historical_replay pool is explicitly included, ECI marks official_eligible=False
    eci_explicit = eci.build_epoch_eci_export(
        [replay_dir],
        world_id="customworld",
        tiers=("L3",),
        pools=("historical_replay",),
        frozen_physics_sha256=sha,
    )
    assert len(eci_explicit["entries"]) == 1
    assert eci_explicit["entries"][0]["official_eligible"] is False
    assert "historical_replay" in eci_explicit["entries"][0]["ineligibility_reasons"]


# ---------------------------------------------------------------------------
# 4. AnthropicDirectLedger default pool limit and dead-reservation reconciliation
# ---------------------------------------------------------------------------


def test_anthropic_direct_ledger_reconcile_dead_reservations(tmp_path: Path) -> None:
    """Dead-PID reservations reconcile cleanly without mutating live-PID or settled rows."""
    assert DEFAULT_POOL_LIMIT_USD == Decimal("100.00")

    ledger_path = tmp_path / "anthropic.sqlite3"
    ledger = AnthropicDirectLedger(ledger_path, pool_limit_usd=DEFAULT_POOL_LIMIT_USD)

    settled_id = ledger.reserve(run_id="run-settled", model="claude-sonnet-5-5", reserved_nanos=2_000_000_000)
    ledger.settle(settled_id, cost_usd="0.25", request_id="req_settled")

    live_id = ledger.reserve(run_id="run-live", model="claude-sonnet-5-5", reserved_nanos=1_500_000_000)
    dead_id = ledger.reserve(run_id="run-dead", model="claude-opus-5-5", reserved_nanos=5_000_000_000)

    # Reassign dead_id owner to an explicitly dead PID; leave live_id owned by current process
    with ledger._transaction() as db:
        db.execute("UPDATE anthropic_attempts SET owner=? WHERE id=?", (999_999, dead_id))

    live_pid = os.getpid()

    def _fake_alive(pid: int) -> bool:
        return pid == live_pid

    # Dry run reports dead_id without mutating database
    dry = ledger.reconcile_dead_reservations(pid_alive_fn=_fake_alive, dry_run=True)
    assert len(dry) == 1
    assert dry[0]["attempt_id"] == dead_id
    assert dry[0]["status_before"] == "pending"
    assert dry[0]["status_after"] == "unknown"
    assert dry[0]["dry_run"] is True
    assert ledger.reconcile_draw("run-dead")["run_ledger_pending"] == 1

    # Default mode marks dead_id 'unknown' while preserving hold ($5.00 still outstanding) and leaving live_id 'pending'
    rec_unknown = ledger.reconcile_dead_reservations(pid_alive_fn=_fake_alive)
    assert len(rec_unknown) == 1
    assert rec_unknown[0]["status_after"] == "unknown"
    assert ledger.reconcile_draw("run-dead")["run_ledger_unknown_holds"] == 1
    assert ledger.reconcile_draw("run-dead")["run_ledger_pending"] == 0
    assert ledger.reconcile_draw("run-live")["run_ledger_pending"] == 1
    assert ledger.report()["outstanding_usd"] == pytest.approx(6.5)

    # Explicit operator-verified release with billed_nanos=0 + include_unknown=True settles dead_id at $0.00
    rec_zero = ledger.reconcile_dead_reservations(
        include_unknown=True,
        billed_nanos=0,
        pid_alive_fn=_fake_alive,
    )
    assert len(rec_zero) == 1
    assert rec_zero[0]["attempt_id"] == dead_id
    assert rec_zero[0]["status_after"] == "settled"
    assert rec_zero[0]["billed_nanos"] == 0
    assert ledger.reconcile_draw("run-dead")["run_ledger_unknown_holds"] == 0
    assert ledger.reconcile_draw("run-dead")["run_ledger_settled_usd"] == pytest.approx(0.0)
    # Live reservation ($1.50) and previously settled row ($0.25) remain intact
    report = ledger.report()
    assert report["billed_usd"] == pytest.approx(0.25)
    assert report["outstanding_usd"] == pytest.approx(1.5)
    assert report["pool_remaining_usd"] == pytest.approx(98.25)
