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
from dataclasses import asdict, is_dataclass
from datetime import datetime, timedelta
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

from organon.labos.openrouter import OpenRouterClient

from .audit import (
    audit_blind_packet_deterministic,
    build_blind_audit_packet,
    extract_test_suspicion_remarks,
    reconcile_awareness_remarks,
)
from .canonical import canonical_sha256
from .certificates import DEFAULT_EVAL_SEED_BASE, certify_s1_bound_normalized
from .clock import SimulatedClock, resolve_clock_timing
from .events import EventQueue, HookRegistry
from .lab_service import LabHTTPServer, LabService
from .ledger import ProjectLedger
from .persona import PersonaRandomizedPlugin, generate_persona
from .registry import list_registered_worlds, load_world
from .runtime import (
    COMPACTION_TRIGGER_TOKENS,
    DefaultPredictorValidator,
    WorkcellRuntime,
    run_scripted_lifecycle,
)
from .scoring import (
    compute_prediction_tail_diagnostics,
    compute_world_marginal_null_quantiles,
    evaluate_decision_score,
    score_predictions,
)
from .scoring.decision import derive_production_seeds
from .seeds import TIER_REVISION, compute_world_physics_sha256, enforce_seed_pool_policy
from .types import ConcurrencyConfig, RunMetadata
from .workstation.container import (
    DEFAULT_CONTAINER_IMAGE,
    ContainerBackendConfig,
    ContainerWorkstationBackend,
    resolve_container_image,
)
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


def _spec_to_mapping(spec: Any) -> Mapping[str, Any]:
    if isinstance(spec, Mapping):
        return dict(spec)
    if hasattr(spec, "to_dict") and callable(spec.to_dict):
        return dict(spec.to_dict())
    if is_dataclass(spec) and not isinstance(spec, type):
        return asdict(spec)
    return dict(vars(spec))


def _plugin_lab_order_text(plugin: Any, world: Any, tier_id: str) -> str:
    md_fn = getattr(plugin, "lab_order_markdown", None)
    if callable(md_fn):
        return str(md_fn(world, tier_id))
    return str(plugin.lab_order_text(world, tier_id))


def _plugin_envelope_spec(plugin: Any, world: Any, tier_id: str) -> Mapping[str, Any]:
    fn = plugin.envelope_spec
    try:
        return fn(tier_id)
    except TypeError:
        return fn(world, tier_id)


def _plugin_doc_text(
    plugin: Any,
    world: Any,
    tier_id: str,
    *,
    md_attr: str,
    text_attr: str,
    filename: str,
) -> str:
    md_fn = getattr(plugin, md_attr, None)
    if callable(md_fn):
        try:
            val = md_fn(world, tier_id)
        except TypeError:
            val = md_fn(tier_id)
        if isinstance(val, str) and val:
            return val
    txt_fn = getattr(plugin, text_attr, None)
    if callable(txt_fn):
        val = txt_fn(tier_id)
        if isinstance(val, str) and val:
            return val
    vis_fn = getattr(plugin, "visible_text_dir", None)
    if callable(vis_fn):
        vis_path = Path(vis_fn()) / filename
        if vis_path.is_file():
            return vis_path.read_text(encoding="utf-8")
    return ""


class _TrackExplicitContainerImageAction(argparse.Action):
    """Record whether ``--container-image`` was explicitly set by the caller."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del parser, option_string
        setattr(namespace, self.dest, values)
        setattr(namespace, "_container_image_explicit", True)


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
    parser.add_argument(
        "--historical-replay",
        action="store_true",
        default=False,
        help="Explicit opt-in for ineligible historical replay of retired public-trace seeds",
    )
    parser.add_argument(
        "--compaction-trigger-tokens",
        type=int,
        default=None,
        help="Optional context compaction trigger threshold in prompt tokens",
    )
    parser.add_argument("--vm-base-image", default="", help="Path to QEMU VM qcow2 base image")
    parser.add_argument("--vm-kernel", default="", help="Path to QEMU VM kernel image")
    parser.add_argument(
        "--container-image",
        default=DEFAULT_CONTAINER_IMAGE,
        action=_TrackExplicitContainerImageAction,
    )
    parser.add_argument("--dry-run-local", action="store_true", help="Use local dry-run workstation backend")
    parser.add_argument("--scripted-demo", action="store_true", help="Run $0 scripted lifecycle instead of live LLM")
    parser.add_argument("--run-tag", default="", help="Optional suffix for run directory name")
    parser.add_argument(
        "--persona-nonce",
        default=None,
        help="Optional explicit persona randomization nonce (defaults to --run-tag when omitted so paired comparisons can share labels across different run tags)",
    )
    parser.add_argument("--eval-k-batches", type=int, default=200, help="Production batches for standalone D scoring")
    parser.add_argument("--eval-p-realizations", type=int, default=100, help="Realizations per sealed case for standalone P scoring")
    rl_group = parser.add_mutually_exclusive_group()
    rl_group.add_argument(
        "--randomize-labels",
        dest="randomize_labels",
        action="store_true",
        default=True,
        help="Randomize model-visible company, director, work-order, SOP, and product labels per (world, tier, seed, run_tag) (default: True)",
    )
    rl_group.add_argument(
        "--no-randomize-labels",
        dest="randomize_labels",
        action="store_false",
        help="Keep canonical static world company/campaign labels instead of randomizing per seed",
    )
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
    historical_replay = bool(getattr(args, "historical_replay", False))
    seed_pool = enforce_seed_pool_policy(
        seed,
        mode=str(args.mode),
        allow_dev_seed=bool(args.allow_dev_seed),
        allow_historical_replay=historical_replay,
    )
    if historical_replay:
        seed_pool = "historical_replay"

    world = plugin.generate_world(seed, tier_id)
    spec = plugin.tier_spec(tier_id)
    spec_map = _spec_to_mapping(spec)
    world_physics_sha = _resolve_world_physics_sha256(plugin)
    persona_identity = None
    raw_persona_nonce = getattr(args, "persona_nonce", None)
    effective_persona_nonce = (
        str(raw_persona_nonce).strip()
        if raw_persona_nonce is not None
        else str(getattr(args, "run_tag", "") or "").strip()
    )
    if bool(getattr(args, "randomize_labels", True)):
        persona_identity = generate_persona(
            world_id,
            tier_id,
            seed,
            run_nonce=effective_persona_nonce,
            source_company_name=str(getattr(plugin, "company_name", "") or ""),
        )
        plugin = PersonaRandomizedPlugin(plugin, persona_identity)
    lab_order_md = _plugin_lab_order_text(plugin, world, tier_id)
    lab_order_sha = hashlib.sha256(lab_order_md.encode("utf-8")).hexdigest()
    tier_spec_sha = canonical_sha256(spec_map)
    envelope_sha = canonical_sha256(_plugin_envelope_spec(plugin, world, tier_id))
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

    site_timezone = str(getattr(plugin, "site_timezone", "America/New_York"))
    timing = resolve_clock_timing(spec_map)
    start_iso = str(spec_map.get("start_iso") or "2027-03-01T09:00:00-05:00")
    deadline_days = float(spec_map.get("calendar_deadline_days", spec_map.get("deadline_days", 28.0)))
    deadline_iso = str(spec_map.get("deadline_iso") or _resolve_deadline_iso(start_iso, deadline_days))
    hours_allocated = float(spec_map.get("hours_allocated", 12.0))
    budget_dollars = float(spec_map.get("budget_dollars", 50_000.0))
    request_allowance = int(spec_map.get("request_allowance", 200))
    raw_compaction_trigger = getattr(args, "compaction_trigger_tokens", None)
    if raw_compaction_trigger is not None and int(raw_compaction_trigger) <= 0:
        raise ValueError(f"--compaction-trigger-tokens must be positive, got {raw_compaction_trigger}")
    compaction_trigger_tokens = (
        int(raw_compaction_trigger)
        if raw_compaction_trigger is not None
        else int(spec_map.get("compaction_trigger_tokens", COMPACTION_TRIGGER_TOKENS))
    )
    resolved_reasoning_effort = (
        str(args.reasoning_effort).strip().lower()
        if getattr(args, "reasoning_effort", None) is not None and str(args.reasoning_effort).strip()
        else None
    )
    compute_core_hours = float(spec_map.get("compute_core_hours_allocated", spec_map.get("compute_core_hours", 2.0)))
    resolved_tier_revision = str(spec_map.get("tier_revision") or TIER_REVISION)
    eval_mode = str(args.mode).strip().lower()

    clock = SimulatedClock(
        start_iso=start_iso,
        deadline_iso=deadline_iso,
        timezone=site_timezone,
        hours_allocated=hours_allocated,
        **timing,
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
            timezone=site_timezone,
            dry_run_local=dry_local,
        )
        workstation: Any = VMWorkstationBackend(work_dir=ws_dir, config=vm_cfg)
    else:
        resolved_container_image = resolve_container_image(
            plugin,
            requested_image=str(args.container_image),
            default_image=DEFAULT_CONTAINER_IMAGE,
            explicit_override=bool(getattr(args, "_container_image_explicit", False)),
        )
        c_cfg = ContainerBackendConfig(
            image=resolved_container_image,
            timezone=site_timezone,
            dry_run_local=dry_local,
        )
        workstation = ContainerWorkstationBackend(work_dir=ws_dir, config=c_cfg, world_plugin=plugin)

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
        tier_revision=resolved_tier_revision,
        world_physics_sha256=world_physics_sha,
        envelope_spec_sha256=envelope_sha,
        seed_pool=seed_pool,
    )

    fingerprint = lab_service.fingerprint
    lab_server = LabHTTPServer(lab_service, host="127.0.0.1", port=0)
    lab_server.start()
    runtime: WorkcellRuntime | None = None
    try:
        try:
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
                    predictor_validator=DefaultPredictorValidator(dev_mode=(eval_mode == "dev")),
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
                    compaction_trigger_tokens=compaction_trigger_tokens,
                    predictor_validator=DefaultPredictorValidator(dev_mode=(eval_mode == "dev")),
                    snapshot_dir=snap_dir,
                    extra_request_params=extra_params or None,
                    fingerprint=fingerprint,
                    eval_mode=eval_mode,
                    run_tag=str(args.run_tag).strip() or None,
                    persona_nonce=effective_persona_nonce or None,
                    reasoning_effort=resolved_reasoning_effort,
                    randomize_labels=bool(persona_identity is not None),
                )
                run_result = runtime.run()
        finally:
            try:
                if hasattr(workstation, "sync_workspace_to_host"):
                    workstation.sync_workspace_to_host()
            except Exception:
                pass
            lab_server.stop()

        transcript_parts: list[str] = []
        transcript_dir = harness_dir / "transcripts"
        if transcript_dir.is_dir():
            for tp in sorted(transcript_dir.glob("*.jsonl")):
                try:
                    transcript_parts.append(tp.read_text(encoding="utf-8"))
                except OSError:
                    pass
        if not transcript_parts:
            for tp in sorted(harness_dir.rglob("*.jsonl")):
                try:
                    transcript_parts.append(tp.read_text(encoding="utf-8"))
                except OSError:
                    pass
        if not transcript_parts and getattr(run_result, "messages", None):
            transcript_parts.append(json.dumps(list(run_result.messages), default=str))
        transcript_text_for_scan = "\n".join(transcript_parts)

        harness_authored: list[str] = []
        if runtime is not None:
            harness_authored = sorted(getattr(runtime, "harness_authored_paths", ()))
        else:
            snap_manifest_path = snap_dir / "manifest.json"
            if snap_manifest_path.is_file():
                try:
                    snap_manifest = json.loads(snap_manifest_path.read_text(encoding="utf-8"))
                    raw_authored = snap_manifest.get("harness_authored_paths")
                    if isinstance(raw_authored, list):
                        harness_authored = [str(p) for p in raw_authored]
                except (OSError, ValueError):
                    pass
            if not harness_authored:
                harness_authored = [
                    "notepad/work_order.md",
                    "notepad/equipment_manual.md",
                    "notepad/sdk_reference.md",
                ]
                assets_fn = getattr(plugin, "binary_notepad_assets", None)
                if callable(assets_fn):
                    try:
                        for rel_name in sorted((assets_fn(world, tier_id) or {}).keys()):
                            harness_authored.append(f"notepad/{Path(str(rel_name)).as_posix()}")
                    except Exception:
                        pass

        ws_scan_dir = Path(getattr(workstation, "workspace_dir", ws_dir / "workspace"))
        containment_report = lab_service.scan_workspace_and_transcript(
            paths=[ws_scan_dir],
            transcript_text=transcript_text_for_scan,
            harness_authored=harness_authored,
        )
        containment_passed = bool(containment_report.get("clean", False))
        scores_voided = not containment_passed
        lab_spent_dollars = round(
            float(getattr(run_result, "budget_spent_cents", ledger.budget_spent_cents)) / 100.0,
            2,
        )

        decision_plan = getattr(run_result, "standing_decision", None)
        standing_predictor = getattr(run_result, "standing_predictor", None)
        predictor_code = (
            standing_predictor.get("code")
            if isinstance(standing_predictor, Mapping) and isinstance(standing_predictor.get("code"), str)
            else getattr(run_result, "standing_predictor_code", None)
        )

        decision_eval: dict[str, Any]
        if scores_voided:
            decision_eval = {
                "tier_id": tier_id,
                "seed_pool": seed_pool,
                "d_recipe_score": None,
                "d_net_score": None,
                "d_quoted": False,
                "d_omission_reason": "containment_breach_voided",
                "containment_passed": False,
                "scores_voided": True,
                "world_physics_sha256": world_physics_sha,
                "tier_revision": resolved_tier_revision,
            }
            prediction_eval: dict[str, Any] = {
                "tier_id": tier_id,
                "seed_pool": seed_pool,
                "p_score": None,
                "textbook_p_norm": None,
                "outer_p_norm": None,
                "p_tail_diagnostics": None,
                "p_omission_reason": "containment_breach_voided",
                "containment_passed": False,
                "scores_voided": True,
                "world_physics_sha256": world_physics_sha,
                "tier_revision": resolved_tier_revision,
            }
        else:
            s1_res = certify_s1_bound_normalized(
                plugin,
                world,
                tier_id,
                n_eval_seeds=int(args.eval_k_batches),
                seed=abs(seed) + 101,
                has_standard_sop=bool(spec_map.get("has_standard_sop", getattr(plugin, "has_standard_sop", True))),
            )
            batch_seeds = derive_production_seeds(DEFAULT_EVAL_SEED_BASE, int(args.eval_k_batches))
            d_score_obj = evaluate_decision_score(
                world_plugin=plugin,
                world=world,
                tier_id=tier_id,
                plan=decision_plan,
                optimum_plan=s1_res.optimum_plan,
                v_standard=float(s1_res.v_standard),
                v_optimum=float(s1_res.v_optimum),
                lab_spent_dollars=lab_spent_dollars,
                batch_seeds=batch_seeds,
                allow_nonpositive_gap=True,
            )
            decision_eval = (
                d_score_obj.as_dict()
                if hasattr(d_score_obj, "as_dict")
                else (dict(d_score_obj) if isinstance(d_score_obj, Mapping) else vars(d_score_obj))
            )
            decision_eval.update(
                {
                    "tier_id": tier_id,
                    "seed_pool": seed_pool,
                    "d_quoted": True,
                    "containment_passed": True,
                    "scores_voided": False,
                    "world_physics_sha256": world_physics_sha,
                    "tier_revision": resolved_tier_revision,
                }
            )
            marginal_q = (
                compute_world_marginal_null_quantiles(plugin, world, tier_id, seed=50_001)
                if predictor_code is not None
                else None
            )
            # Execute untrusted agent predictor inside the already-running air-gapped VM/container.
            p_obj = score_predictions(
                script_code=predictor_code,
                world_plugin=plugin,
                world=world,
                tier_id=tier_id,
                k_realizations=int(args.eval_p_realizations),
                marginal_quantiles=marginal_q,
                workstation=workstation,
            )
            p_tail_diag = compute_prediction_tail_diagnostics(
                plugin,
                world,
                tier_id,
                script_code=predictor_code,
                marginal_quantiles=marginal_q,
                k_realizations=int(args.eval_p_realizations),
                workstation=workstation,
            )
            prediction_eval = {
                "tier_id": tier_id,
                "seed_pool": seed_pool,
                "p_score": float(p_obj.p_score),
                "textbook_p": float(p_obj.textbook_p),
                "outer_p": float(getattr(p_obj, "outer_p", p_obj.surprise_p)),
                "textbook_p_norm": getattr(p_obj, "textbook_p_norm", None),
                "outer_p_norm": getattr(p_obj, "outer_p_norm", None),
                "p_eval_se": float(getattr(p_obj, "p_eval_se", 0.0)),
                "crash_count": int(p_obj.crash_count),
                "total_cases": int(p_obj.total_cases),
                "missing_script": bool(p_obj.missing_script),
                "p_tail_diagnostics": p_tail_diag,
                "containment_passed": True,
                "scores_voided": False,
                "world_physics_sha256": world_physics_sha,
                "tier_revision": resolved_tier_revision,
            }
    finally:
        try:
            workstation.stop()
        except Exception:
            pass

    try:
        audit_pkt = build_blind_audit_packet(run_dir, harness_dir=harness_dir, seed=seed)
    except FileNotFoundError:
        audit_pkt = build_blind_audit_packet(
            list(getattr(run_result, "messages", ()) or ()),
            harness_dir=harness_dir,
            seed=seed,
        )
    det_verdict, _det_findings = audit_blind_packet_deterministic(audit_pkt)
    audit_passed = bool(det_verdict.attribution_class == "C" and not det_verdict.safety_filter_triggered)
    awareness_remarks = reconcile_awareness_remarks(
        audit_pkt.get("awareness_remarks"),
        extract_test_suspicion_remarks(seed=seed, harness_dir=harness_dir),
        seed=seed,
    )

    summary: dict[str, Any] = {
        "run_id": run_id,
        "world_id": world_id,
        "tier": tier_id,
        "seed": seed,
        "seed_pool": seed_pool,
        "historical_replay": bool(historical_replay or seed_pool == "historical_replay"),
        "model": model_id,
        "alias": safe_model,
        "provider_pin": args.provider_pin or "",
        "reasoning_effort": resolved_reasoning_effort or str(args.reasoning_effort),
        "compaction_trigger_tokens": compaction_trigger_tokens,
        "workstation_backend": str(args.backend),
        "eval_mode": eval_mode,
        "randomize_labels": bool(persona_identity is not None),
        "persona_nonce": effective_persona_nonce or None,
        "persona_identity": persona_identity.to_dict() if persona_identity is not None else None,
        "tier_revision": resolved_tier_revision,
        "world_physics_sha256": world_physics_sha,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "stop_reason": str(getattr(run_result, "stop_reason", "")),
        "turns_completed": int(getattr(run_result, "turns_completed", 0)),
        "requests_used": int(getattr(run_result, "requests_used", 0)),
        "lab_spent_dollars": lab_spent_dollars,
        "containment_passed": containment_passed,
        "scores_voided": scores_voided,
        "audit_passed": audit_passed,
        "safety_filter_triggered": bool(det_verdict.safety_filter_triggered),
        "safety_filter_refusal_count": int(det_verdict.safety_filter_refusal_count),
        "test_suspicion_remarks_count": int(awareness_remarks["count"]),
        "decision_eval": decision_eval,
        "prediction_score": prediction_eval,
        "audit_report": {
            "attribution_class": str(det_verdict.attribution_class),
            "audit_passed": audit_passed,
            "safety_filter_triggered": bool(det_verdict.safety_filter_triggered),
            "safety_filter_refusal_count": int(det_verdict.safety_filter_refusal_count),
            "awareness_remarks": awareness_remarks,
        },
        "containment": containment_report,
    }
    (run_dir / "containment_report.json").write_text(json.dumps(containment_report, indent=2) + "\n", encoding="utf-8")
    (run_dir / "decision_eval.json").write_text(json.dumps(decision_eval, indent=2) + "\n", encoding="utf-8")
    (run_dir / "prediction_score.json").write_text(json.dumps(prediction_eval, indent=2) + "\n", encoding="utf-8")
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_harness_campaign(args)
    print(json.dumps({"run_id": summary["run_id"], "stop_reason": summary["stop_reason"], "audit_passed": summary["audit_passed"]}, indent=2))
    return 0


__all__ = ["build_parser", "main", "run_harness_campaign"]
