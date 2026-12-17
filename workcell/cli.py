"""Command-line entry points for the v2 workcell engine (no files under scripts/)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Sequence

from .registry import list_registered_worlds, load_world
from .visible_registry import audit_all_model_visible_text


REPO_ROOT = Path(__file__).resolve().parents[1]

FROZEN_LDB_V1_SCORING_DIGESTS: dict[str, str] = {
    "workcell/scoring/decision.py": "4aae7616fda3d879d508471a16015f3750814d3b54d3e4e3070990573e801502",
    "workcell/scoring/prediction.py": "64f777021aa6d7d3f9ae0cd37696fa55325c82a870ca26d0feca4787f09a6fcf",
    "workcell/scoring/self_forecast.py": "bbe7ace44192e6005b86f44babb44d4e1de1eeab167781fb8b084df31bbce0f2",
    "workcell/scoring/funnel.py": "d8bbc7828a1c7ac0a417611aed9354ce976d5c707cb519f28f077be9234c6ac5",
}

FROZEN_CONTRACT_DIGESTS: dict[str, str] = {
    **FROZEN_LDB_V1_SCORING_DIGESTS,
    "organon/gyms/mechanics.py": "3bfc1bab6f3ab618a2084093976466e61dc760864a65f0d077cb401f9f242d6f",
    "organon/gyms/thermal_v2.py": "1492f4896676aa305b1ae32005c56cbf0cccec4a3b74ecc53282935dbae534bb",
    "organon/gyms/gene_regulation_v2.py": "5a1aba9681ce48c706260aff78bc0813cb7fef4cdc63bde5317c8a28499a77a8",
    "organon/gyms/kinetics_v3.py": "31f827cb534a263e936a8e9f4b57ce9946da4af0be9c8a6544ce52d7f4b67e20",
    "organon/score/ensemble.py": "d903fda28bcbdf8430d240240063045ef1620b3f50101a3f412aff592d771b21",
    "config/oscillator-v1-charter.md": "7c4fa269cc5c195857d3def7184c2a0f7b3bff541450d0a500483ce351cf22f2",
    "uv.lock": "88b0c6ee08ddd374d25f81fc3499978e4e498a4e68a1e7d4530159c1fc6d6ffc",
}

# Pinned files that only the private monorepo carries. The public release omits them.
PRIVATE_ONLY_DIGESTS: frozenset[str] = frozenset(
    {
        "organon/gyms/mechanics.py",
        "organon/gyms/thermal_v2.py",
        "organon/gyms/gene_regulation_v2.py",
        "organon/gyms/kinetics_v3.py",
        "uv.lock",
    }
)


def _cmd_info(_args: argparse.Namespace) -> int:
    worlds = list_registered_worlds()
    print(json.dumps({"registered_worlds": list(worlds)}, indent=2))
    return 0


def _expected_frozen_digests() -> dict[str, str]:
    digests = dict(FROZEN_CONTRACT_DIGESTS)
    pyproject_path = REPO_ROOT / "pyproject.toml"
    is_monorepo_pkg = (
        pyproject_path.is_file()
        and re.search(
            r'(?m)^name\s*=\s*"organon-benchmark"\s*$',
            pyproject_path.read_text(encoding="utf-8"),
        )
        is not None
    )
    if not is_monorepo_pkg:
        for rel in PRIVATE_ONLY_DIGESTS:
            digests.pop(rel, None)
    return digests


def _cmd_verify_digests(_args: argparse.Namespace) -> int:
    mismatches: dict[str, dict[str, str]] = {}
    expected_digests = _expected_frozen_digests()
    for rel, expected in expected_digests.items():
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        if actual != expected:
            mismatches[rel] = {"expected": expected, "actual": actual}
    print(json.dumps({"ok": not mismatches, "checked": len(expected_digests), "mismatches": mismatches}, indent=2))
    return 0 if not mismatches else 1


def _cmd_audit_visible(args: argparse.Namespace) -> int:
    from .runtime import build_tool_schemas

    plugin = load_world(args.world)
    world = plugin.generate_world(args.seed, args.tier)
    report = audit_all_model_visible_text(
        world_plugin=plugin,
        world=world,
        tier_id=args.tier,
        tool_schemas=build_tool_schemas(),
        client_source_path=REPO_ROOT / "workcell" / "client.py",
    )
    print(
        json.dumps(
            {
                "passed": report.passed,
                "scanned_count": len(report.scanned_sources),
                "findings": [{"source": f.source, "kind": f.kind, "detail": f.detail} for f in report.findings],
            },
            indent=2,
        )
    )
    return 0 if report.passed else 1


def _cmd_scripted_lifecycle(args: argparse.Namespace) -> int:
    from contextlib import nullcontext
    from datetime import datetime, timedelta
    import inspect
    import tempfile

    from .canonical import canonical_sha256
    from .clock import SimulatedClock, resolve_clock_timing
    from .events import EventQueue, HookRegistry
    from .lab_service import LabService
    from .ledger import ProjectLedger
    from .runtime import DefaultPredictorValidator, run_scripted_lifecycle
    from .seeds import compute_world_physics_sha256
    from .types import ConcurrencyConfig, RunMetadata
    from .workstation.container import (
        ContainerBackendConfig,
        ContainerWorkstationBackend,
        resolve_container_image,
    )

    plugin = load_world(args.world)
    tier_id = str(args.tier)
    seed = int(args.seed)
    world = plugin.generate_world(seed, tier_id)
    tier_spec = dict(plugin.tier_spec(tier_id))
    env_spec = dict(plugin.envelope_spec(tier_id))

    start_iso = str(tier_spec["start_iso"])
    if tier_spec.get("deadline_iso"):
        deadline_iso = str(tier_spec["deadline_iso"])
    else:
        deadline_days = int(tier_spec.get("deadline_days", 28))
        deadline_iso = (datetime.fromisoformat(start_iso) + timedelta(days=deadline_days)).isoformat()

    clock = SimulatedClock(
        start_iso=start_iso,
        deadline_iso=deadline_iso,
        timezone=plugin.site_timezone,
        hours_allocated=float(tier_spec.get("hours_allocated", 40.0)),
        **resolve_clock_timing(tier_spec),
    )
    event_queue = EventQueue(run_seed=seed)
    hook_registry = HookRegistry()
    ledger = ProjectLedger.from_tier_spec(tier_spec)
    ledger.bind_clock(clock)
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

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    dir_ctx = (
        nullcontext(out_dir)
        if out_dir is not None
        else tempfile.TemporaryDirectory(prefix=f"workcell-scripted-{plugin.world_id}-{tier_id}-")
    )
    with dir_ctx as raw_root:
        root = Path(raw_root)
        ws_dir = root / "workstation"
        harness_dir = root / "harness"
        snapshot_dir = root / "snapshot"
        ws_dir.mkdir(parents=True, exist_ok=True)
        harness_dir.mkdir(parents=True, exist_ok=True)
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        workstation = ContainerWorkstationBackend(
            work_dir=ws_dir,
            config=ContainerBackendConfig(
                image=resolve_container_image(plugin),
                dry_run_local=True,
                timezone=plugin.site_timezone,
                shift_duration_seconds=float(clock.shift_duration_minutes * 60),
            ),
        )
        phys_fn = getattr(plugin, "physics_sha256", None)
        if callable(phys_fn):
            world_physics_sha = str(phys_fn())
        else:
            plugin_file = inspect.getsourcefile(type(plugin))
            if plugin_file:
                world_physics_sha = compute_world_physics_sha256(Path(plugin_file).resolve().parent)
            else:
                world_physics_sha = canonical_sha256({"world_id": plugin.world_id})

        metadata = RunMetadata(
            git_commit="cli",
            spec_sha256=canonical_sha256(env_spec),
            lab_order_sha256=canonical_sha256({"text": plugin.lab_order_text(world, tier_id)}),
            tier_spec_sha256=canonical_sha256(tier_spec),
            model_profile={"model": "scripted-lifecycle"},
            concurrency=ConcurrencyConfig(max_concurrent_runs=1, threads_per_run=1, housekeeping_threads=1),
            world_id=plugin.world_id,
            tier_id=tier_id,
            run_seed=seed,
            is_development_world=True,
            tier_revision=str(tier_spec.get("tier_revision") or "LDB-v2.0"),
            world_physics_sha256=world_physics_sha,
            envelope_spec_sha256=canonical_sha256(env_spec),
        )
        result = run_scripted_lifecycle(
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
            snapshot_dir=snapshot_dir,
            predictor_validator=DefaultPredictorValidator(n_draws=10, determinism_checks=2),
        )

    print(
        json.dumps(
            {
                "world_id": plugin.world_id,
                "tier_id": tier_id,
                "stop_reason": str(result.stop_reason),
                "requests_used": result.requests_used,
                "hours_used": result.hours_used,
                "has_standing_decision": result.standing_decision is not None,
                "has_standing_predictor": result.standing_predictor is not None,
                "final_window_status": (
                    result.final_window_outcome.status if result.final_window_outcome is not None else None
                ),
                "output_dir": str(out_dir) if out_dir is not None else None,
            },
            indent=2,
        )
    )
    return 0


def _run_default_tier_certificates(
    plugin: Any,
    *,
    tier_id: str,
    base_seed: int,
    k_batches: int = 200,
    max_workers: int = 4,
) -> dict[str, object]:
    """Run world-agnostic S1 + S7 CPU certificates using ``workcell.certificates``."""
    from .certificates import certify_s1_bound_normalized, certify_s7_lifecycle

    world = plugin.generate_world(int(base_seed), tier_id)
    s1 = certify_s1_bound_normalized(
        plugin,
        world,
        tier_id,
        n_eval_seeds=int(k_batches),
        n_search_seeds=min(int(k_batches), 40),
        n_random_plans=min(200, max(40, int(k_batches))),
        de_maxiter=20,
        de_popsize=8,
        n_sobol_starts=64,
        n_local_polishes=4,
        max_workers=int(max_workers),
    )
    s7 = certify_s7_lifecycle(
        plugin,
        world,
        tier_id,
        v_standard=s1.v_standard,
        v_optimum=s1.v_optimum,
        run_seed=int(base_seed) + 33_000,
        n_eval_seeds=min(int(k_batches), 40),
        realizations_per_case=10,
    )
    passed = bool(s1.passed and s7.passed)
    return {
        "world_id": str(getattr(plugin, "world_id", "unknown")),
        "tier_id": str(tier_id),
        "seed": int(base_seed),
        "k_batches": int(k_batches),
        "passed": passed,
        "s1": {
            "passed": s1.passed,
            "v_optimum": s1.v_optimum,
            "v_standard": s1.v_standard,
            "optimizer_rel_gap": s1.optimizer_rel_gap,
            "gate_1_bound_certified": s1.gate_1_bound_certified,
            "gate_2_r5_standard_positive": s1.gate_2_r5_standard_positive,
            "gate_3_luck_floor_passed": s1.gate_3_luck_floor_passed,
            "gate_4_range_passed": s1.gate_4_range_passed,
            "vstar_interlock_rate": s1.vstar_interlock_rate,
            "vstar_rejection_prob": s1.vstar_rejection_prob,
            "failures": list(s1.failures),
        },
        "s7": {
            "passed": s7.passed,
            "harness_faults": list(s7.harness_faults),
            "orders_placed": s7.orders_placed,
            "orders_completed": s7.orders_completed,
        },
    }


def _cmd_certify(args: argparse.Namespace) -> int:
    plugin = load_world(args.world)
    cert_fn = getattr(plugin, "run_tier_certificates", None)
    summary = (
        cert_fn(tier_id=args.tier, base_seed=args.seed)
        if callable(cert_fn)
        else None
    )
    if summary is None:
        summary = _run_default_tier_certificates(
            plugin,
            tier_id=args.tier,
            base_seed=int(args.seed),
            k_batches=int(getattr(args, "k_batches", 200)),
            max_workers=int(getattr(args, "max_workers", 4)),
        )
    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary.get("passed", False) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="workcell", description="Workcell simulation and evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="List registered worlds")
    p_info.set_defaults(func=_cmd_info)

    p_dig = sub.add_parser("verify-digests", help="Verify frozen v1 contract SHA-256 digests")
    p_dig.set_defaults(func=_cmd_verify_digests)

    p_vis = sub.add_parser("audit-visible", help="Audit all model-visible strings for a world")
    p_vis.add_argument("--world", default="bioreactor")
    p_vis.add_argument("--tier", default="L1")
    p_vis.add_argument("--seed", type=int, default=1001)
    p_vis.set_defaults(func=_cmd_audit_visible)

    p_life = sub.add_parser("scripted-lifecycle", help="Run $0 full scripted lifecycle")
    p_life.add_argument("--world", default="bioreactor")
    p_life.add_argument("--tier", default="L1")
    p_life.add_argument("--seed", type=int, default=1001)
    p_life.add_argument("--output-dir", default=None)
    p_life.set_defaults(func=_cmd_scripted_lifecycle)

    p_cert = sub.add_parser("certify", help="Run CPU solvability & incentive certificates")
    p_cert.add_argument("--world", default="bioreactor")
    p_cert.add_argument("--tier", default="L1")
    p_cert.add_argument("--seed", type=int, default=1001)
    p_cert.add_argument("--k-batches", type=int, default=200)
    p_cert.add_argument("--max-workers", type=int, default=4)
    p_cert.set_defaults(func=_cmd_certify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
