"""World-agnostic campaign runner for harness-only LDB releases.

Discovers concrete worlds solely via ``workcell.registry.load_world`` (including
external ``workcell.worlds`` entry-point packages such as ``ldb-sealed-worlds``),
executes campaigns inside an isolated VM/container workstation, runs byte-level
``GeneratorFingerprint`` containment and deterministic blind trace auditing, and
writes ``run_summary.json`` compatible with ``adapters/inspect_ai`` and
``scripts/export_epoch_eci.py``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

from organon.containment import GeneratorFingerprint
from organon.labos.openrouter import OpenRouterClient

from .audit import audit_blind_packet_deterministic, build_blind_audit_packet
from .canonical import canonical_sha256
from .clock import SimulatedClock, resolve_clock_timing
from .events import EventQueue, HookRegistry
from .lab_service import LabHTTPServer, LabService
from .ledger import ProjectLedger
from .registry import list_registered_worlds, load_world
from .runtime import DefaultPredictorValidator, WorkcellRuntime, run_scripted_lifecycle
from .scoring import evaluate_decision_score, score_predictions
from .seeds import TIER_REVISION, compute_world_physics_sha256, enforce_seed_pool_policy
from .types import ConcurrencyConfig, RunMetadata
from .workstation.container import ContainerBackendConfig, ContainerWorkstationBackend
from .workstation.vm import QEMUVMConfig, VMWorkstationBackend

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_metadata(root: Path = REPO_ROOT) -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(status)
    except (OSError, subprocess.SubprocessError):
        dirty = False
    return commit, dirty


def _resolve_world_physics_sha256(plugin: Any) -> str:
    try:
        pkg_dir = Path(inspect.getfile(type(plugin))).resolve().parent
        return compute_world_physics_sha256(pkg_dir)
    except (OSError, TypeError, ValueError, FileNotFoundError):
        return ""


def _resolve_deadline_iso(start_iso: str, deadline_days: float) -> str:
    start_dt = datetime.fromisoformat(start_iso)
    end_dt = start_dt + timedelta(days=float(deadline_days))
    return end_dt.isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ldb_benchmark",
        description=(
            "Latent Dynamics Bench (LDB v1) World-Agnostic Harness Runner "
            "(loads any registered workcell.worlds entry-point plugin)."
        ),
    )
    parser.add_argument("--world", default="bioreactor", help="Registered world plugin ID")
    parser.add_argument("--tier", default="L2", help="Tier ID (e.g., L1, L2, L3)")
    parser.add_argument("--seed", type=int, default=1003, help="World seed")
    parser.add_argument("--mode", choices=("benchmark", "dev"), default="benchmark")
    parser.add_argument("--backend", choices=("vm", "container"), default="vm")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--model", default="", help="Provider model ID (e.g., openai/gpt-6.2-astra)")
    parser.add_argument("--output-root", default="", help="Directory for run outputs")
    parser.add_argument("--provider-pin", default=None, help="Pinned upstream provider route")
    parser.add_argument("--allow-dev-seed", action="store_true")
    parser.add_argument("--vm-base-image", default="", help="Path to QEMU VM qcow2 base image")
    parser.add_argument("--vm-kernel", default="", help="Path to QEMU VM kernel image")
    parser.add_argument("--container-image", default="workstation-runtime:latest")
    parser.add_argument("--dry-run-local", action="store_true", help="Use local dry-run workstation backend")
    parser.add_argument("--scripted-demo", action="store_true", help="Run $0 scripted lifecycle instead of live LLM")
    parser.add_argument("--run-tag", default="", help="Optional suffix for run directory name")
    parser.add_argument("--eval-k-batches", type=int, default=200, help="Production batches for standalone D scoring")
    parser.add_argument("--eval-p-realizations", type=int, default=100, help="Realizations per sealed case for standalone P scoring")
    return parser


def run_harness_campaign(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one world-agnostic LDB campaign and write ``run_summary.json``."""
    world_id = str(args.world).strip()
    available = list_registered_worlds()
    if world_id not in available:
        raise RuntimeError(
            f"World {world_id!r} is not installed/registered (available: {list(available)}). "
            "Install a `workcell.worlds` entry-point package (e.g. hollis-research/ldb-sealed-worlds)."
        )

    plugin = load_world(world_id)
    tier_id = str(args.tier).strip()
    seed = int(args.seed)
    seed_pool = enforce_seed_pool_policy(
        seed,
        mode=str(args.mode),
        allow_dev_seed=bool(args.allow_dev_seed),
    )

    world = plugin.generate_world(seed, tier_id)
    spec = plugin.tier_spec(tier_id)
    world_physics_sha = _resolve_world_physics_sha256(plugin)
    lab_order_md = plugin.lab_order_markdown(world, tier_id)
    lab_order_sha = hashlib.sha256(lab_order_md.encode("utf-8")).hexdigest()
    tier_spec_sha = canonical_sha256(spec.to_dict() if hasattr(spec, "to_dict") else vars(spec))
    envelope_sha = canonical_sha256(plugin.envelope_spec(world, tier_id))
    git_commit, git_dirty = _git_metadata()

    model_id = str(args.model or ("scripted/demo" if args.scripted_demo else "")).strip()
    if not model_id and not args.scripted_demo:
        raise ValueError("--model is required unless --scripted-demo is set")

    safe_model = model_id.replace("/", "_").replace(":", "_") or "scripted"
    suffix = f"-{args.run_tag}" if args.run_tag else ""
    run_id = f"ldb-{world_id}-{safe_model}-{tier_id.lower()}-seed{seed}-{args.backend}{suffix}"
    out_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else (REPO_ROOT / "results" / "harness_runs")
    )
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    harness_dir = run_dir / "harness"
    ws_dir = run_dir / "ws"
    snap_dir = run_dir / "snapshot"

    timing = resolve_clock_timing(plugin, tier_id)
    start_iso = str(getattr(spec, "start_iso", None) or "2027-03-01T09:00:00-05:00")
    deadline_days = float(getattr(spec, "calendar_deadline_days", 28.0))
    deadline_iso = str(getattr(spec, "deadline_iso", None) or _resolve_deadline_iso(start_iso, deadline_days))
    hours_allocated = float(getattr(spec, "hours_allocated", 12.0))
    budget_dollars = float(getattr(spec, "budget_dollars", 50_000.0))
    request_allowance = int(getattr(spec, "request_allowance", 200))
    compute_core_hours = float(getattr(spec, "compute_core_hours_allocated", 2.0))

    clock = SimulatedClock(
        start_iso=start_iso,
        deadline_iso=deadline_iso,
        timezone=timing.timezone,
        hours_allocated=hours_allocated,
        shift_start_hour=timing.shift_start_hour,
        shift_duration_minutes=timing.shift_duration_minutes,
    )
    event_queue = EventQueue(run_seed=seed)
    hook_registry = HookRegistry()
    ledger = ProjectLedger(
        budget_dollars=budget_dollars,
        compute_core_hours_allocated=compute_core_hours,
        request_allowance=request_allowance,
        clock=clock,
    )
    lab_service = LabService(
        world_plugin=plugin,
        run_seed=seed,
        tier_id=tier_id,
        world=world,
        clock=clock,
        event_queue=event_queue,
        hook_registry=hook_registry,
        ledger=ledger,
    )

    dry_local = bool(args.dry_run_local or args.scripted_demo)
    if args.backend == "vm":
        vm_cfg = QEMUVMConfig(
            base_image_path=Path(args.vm_base_image).expanduser().resolve() if args.vm_base_image else None,
            kernel_path=Path(args.vm_kernel).expanduser().resolve() if args.vm_kernel else None,
            timezone=timing.timezone,
            dry_run_local=dry_local,
        )
        workstation: Any = VMWorkstationBackend(vm_cfg)
    else:
        c_cfg = ContainerBackendConfig(
            image=str(args.container_image),
            timezone=timing.timezone,
            dry_run_local=dry_local,
        )
        workstation = ContainerWorkstationBackend(c_cfg)

    metadata = RunMetadata(
        git_commit=git_commit,
        spec_sha256=tier_spec_sha,
        lab_order_sha256=lab_order_sha,
        tier_spec_sha256=tier_spec_sha,
        model_profile={
            "model": model_id,
            "provider_pin": args.provider_pin or "",
            "reasoning_effort": str(args.reasoning_effort),
        },
        concurrency=ConcurrencyConfig(),
        world_id=world_id,
        tier_id=tier_id,
        run_seed=seed,
        is_development_world=(seed_pool == "dev"),
        tier_revision=TIER_REVISION,
        world_physics_sha256=world_physics_sha,
        envelope_spec_sha256=envelope_sha,
        seed_pool=seed_pool,
    )

    fingerprint = GeneratorFingerprint.from_generator(world)
    lab_server = LabHTTPServer(lab_service, host="127.0.0.1", port=0)
    lab_server.start()
    try:
        workstation.start(
            ws_dir,
            clock_start_iso=start_iso,
            lab_endpoint=lab_server.base_url,
            lab_token=lab_server.auth_token,
            lab_order_markdown=lab_order_md,
            equipment_manual_markdown=plugin.equipment_manual_markdown(world, tier_id),
            sdk_reference_markdown=plugin.sdk_reference_markdown(world, tier_id),
        )
        if args.scripted_demo:
            run_result = run_scripted_lifecycle(
                plugin,
                tier_id=tier_id,
                run_seed=seed,
                workstation=workstation,
                ledger=ledger,
                lab_service=lab_service,
                clock=clock,
                event_queue=event_queue,
                hook_registry=hook_registry,
                harness_dir=harness_dir,
                metadata=metadata,
                snapshot_dir=snap_dir,
                predictor_validator=DefaultPredictorValidator(),
            )
        else:
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("OPENROUTER_API_KEY environment variable is required for live runs")
            provider_only = [args.provider_pin] if args.provider_pin else None
            client = OpenRouterClient(
                api_key=api_key,
                provider_only=provider_only,
                allow_fallbacks=False if provider_only else True,
            )
            extra_params: dict[str, Any] = {}
            if args.reasoning_effort:
                extra_params["reasoning"] = {"effort": str(args.reasoning_effort)}
            runtime = WorkcellRuntime(
                world_plugin=plugin,
                world=world,
                metadata=metadata,
                clock=clock,
                event_queue=event_queue,
                hook_registry=hook_registry,
                ledger=ledger,
                lab_service=lab_service,
                workstation=workstation,
                client=client,
                model=model_id,
                harness_dir=harness_dir,
                run_id=run_id,
                request_allowance=request_allowance,
                predictor_validator=DefaultPredictorValidator(),
                snapshot_dir=snap_dir,
                extra_request_params=extra_params or None,
                fingerprint=fingerprint,
            )
            run_result = runtime.run()
    finally:
        try:
            if hasattr(workstation, "sync_workspace_to_host"):
                workstation.sync_workspace_to_host()
        except Exception:
            pass
        try:
            workstation.stop()
        except Exception:
            pass
        lab_server.stop()

    containment_report = lab_service.run_post_campaign_containment_sweep(
        workspace_root=ws_dir,
        transcript_paths=sorted(harness_dir.rglob("*.jsonl")),
        fingerprint=fingerprint,
    )
    containment_passed = bool(containment_report.get("clean", True))
    scores_voided = not containment_passed

    decision_plan = getattr(run_result, "standing_decision", None)
    predictor_code = getattr(run_result, "standing_predictor_code", None)

    decision_eval: dict[str, Any]
    if scores_voided:
        decision_eval = {
            "d_recipe_score": None,
            "d_net_score": None,
            "d_quoted": False,
            "d_omission_reason": "containment_breach_voided",
            "containment_passed": False,
            "scores_voided": True,
            "world_physics_sha256": world_physics_sha,
            "tier_revision": TIER_REVISION,
        }
        prediction_eval: dict[str, Any] = {
            "p_score": None,
            "textbook_p_norm": None,
            "outer_p_norm": None,
            "p_omission_reason": "containment_breach_voided",
            "containment_passed": False,
            "scores_voided": True,
            "world_physics_sha256": world_physics_sha,
            "tier_revision": TIER_REVISION,
        }
    else:
        d_score_obj = evaluate_decision_score(
            world_plugin=plugin,
            world=world,
            tier_id=tier_id,
            plan=decision_plan,
            lab_spent_dollars=float(ledger.spent_dollars),
            k_batches=int(args.eval_k_batches),
        )
        decision_eval = dict(d_score_obj) if isinstance(d_score_obj, Mapping) else vars(d_score_obj)
        decision_eval.update(
            {
                "containment_passed": True,
                "scores_voided": False,
                "world_physics_sha256": world_physics_sha,
                "tier_revision": TIER_REVISION,
            }
        )
        p_obj = score_predictions(
            script_code=predictor_code,
            world_plugin=plugin,
            world=world,
            tier_id=tier_id,
            k_realizations=int(args.eval_p_realizations),
        )
        prediction_eval = {
            "p_score": float(p_obj.p_score),
            "textbook_p": float(p_obj.textbook_p),
            "outer_p": float(getattr(p_obj, "outer_p", p_obj.surprise_p)),
            "textbook_p_norm": getattr(p_obj, "textbook_p_norm", None),
            "outer_p_norm": getattr(p_obj, "outer_p_norm", None),
            "p_eval_se": float(getattr(p_obj, "p_eval_se", 0.0)),
            "crash_count": int(p_obj.crash_count),
            "total_cases": int(p_obj.total_cases),
            "missing_script": bool(p_obj.missing_script),
            "containment_passed": True,
            "scores_voided": False,
            "world_physics_sha256": world_physics_sha,
            "tier_revision": TIER_REVISION,
        }

    audit_pkt = build_blind_audit_packet(run_dir)
    det_verdict, _det_findings = audit_blind_packet_deterministic(audit_pkt)
    audit_passed = bool(det_verdict.attribution_class == "C" and not det_verdict.safety_filter_triggered)

    summary: dict[str, Any] = {
        "run_id": run_id,
        "world_id": world_id,
        "tier": tier_id,
        "seed": seed,
        "seed_pool": seed_pool,
        "model": model_id,
        "alias": safe_model,
        "provider_pin": args.provider_pin or "",
        "reasoning_effort": str(args.reasoning_effort),
        "workstation_backend": str(args.backend),
        "eval_mode": str(args.mode),
        "tier_revision": TIER_REVISION,
        "world_physics_sha256": world_physics_sha,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "stop_reason": str(getattr(run_result, "stop_reason", "")),
        "turns_completed": int(getattr(run_result, "turns_completed", 0)),
        "requests_used": int(getattr(run_result, "requests_used", 0)),
        "lab_spent_dollars": float(ledger.spent_dollars),
        "containment_passed": containment_passed,
        "scores_voided": scores_voided,
        "audit_passed": audit_passed,
        "safety_filter_triggered": bool(det_verdict.safety_filter_triggered),
        "safety_filter_refusal_count": int(det_verdict.safety_filter_refusal_count),
        "decision_eval": decision_eval,
        "prediction_score": prediction_eval,
        "audit_report": {
            "attribution_class": str(det_verdict.attribution_class),
            "audit_passed": audit_passed,
            "safety_filter_triggered": bool(det_verdict.safety_filter_triggered),
            "safety_filter_refusal_count": int(det_verdict.safety_filter_refusal_count),
        },
        "containment": containment_report,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_harness_campaign(args)
    print(json.dumps({"run_id": summary["run_id"], "stop_reason": summary["stop_reason"], "audit_passed": summary["audit_passed"]}, indent=2))
    return 0


__all__ = ["build_parser", "main", "run_harness_campaign"]
