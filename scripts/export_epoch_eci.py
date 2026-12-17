#!/usr/bin/env python3
"""Export completed LDB v1 · Bioreactor run directories to Epoch AI ECI-ready JSON and CSV.

Publishes strictly unpooled commercial decision (``D_recipe``) and out-of-distribution
mechanistic forecasting (``P``) headlines on both native ``-100 to 100`` (primary LDB scale)
and clipped ``0–1`` ECI scales (``min(1.0, max(0.0, score) / 100.0)`` — a lossy external
ingestion transform applied post-aggregation), separated by seed pool
(``validation`` vs ``sealed_leaderboard``) with full provenance, strict ``experiment_identity``
cohort guards, and eligibility flags.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workcell.audit import detect_safety_filter_refusals, detect_transport_safety_filter_errors
from workcell.refusal import (
    CLEAN_STOP_REASONS,
    REFUSAL_TYPE_NONE,
    classify_run_refusal,
    scan_run_dir_safety_filter_refusals,
)
from workcell.registry import list_registered_worlds, load_world
from workcell.seeds import TIER_REVISION, classify_seed_pool, compute_world_physics_sha256
from workcell.snapshot import evaluate_run_eligibility

SCHEMA_VERSION: str = "ldb_epoch_eci_v1"
BENCHMARK_NAME: str = "Latent Dynamics Bench v1 (LDB v1 · Bioreactor)"
PUBLISHER: str = "Hollis Research"
WORLD_ID: str = "bioreactor"
WORLD_REVISION: int = 2
FROZEN_BIOREACTOR_V1_PHYSICS_SHA256: str = (
    "a332ae8add61eb59349fb1a0fa8df000e208fd2488114f49cbefff4ced81fd91"
)
FROZEN_BIOREACTOR_V2_PHYSICS_SHA256: str = (
    "1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1"
)
V1_TIERS: tuple[str, ...] = ("L1", "L2", "L3")
ALL_TIERS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")
DEFAULT_POOLS: tuple[str, ...] = ("validation", "sealed_leaderboard")
DEFAULT_RUNS_DIR: Path = REPO_ROOT / "results" / "phase2" / "o010-shiftwork" / "ladder" / "runs"

_UNPINNED_SENTINELS: frozenset[str] = frozenset(
    {"", "auto", "unpinned", "none", "null", "any", "default"}
)
DEFAULT_BOOTSTRAP_REPS: int = 10_000
DEFAULT_BOOTSTRAP_SEED: int = 20260401
SAFETY_FILTER_REFUSAL_MAX_FRACTION: float = 0.05
QUARANTINE_INELIGIBILITY_REASON: str = "quarantined_cell_vstar_challenged"
REFERENCE_MISMATCH_INELIGIBILITY_REASON: str = "mismatched_cell_reference_optimum"
EXPERIMENT_IDENTITY_FIELDS: tuple[str, ...] = (
    "world_id",
    "world_physics_sha256",
    "tier_id",
    "tier_revision",
    "hours_allocated",
    "action_minutes",
    "request_allowance",
    "tool_policy_or_mode",
    "ablation_flag_or_tag_class",
    "scorer_revision",
)
_CLEAN_STOP_REASONS: frozenset[str] = CLEAN_STOP_REASONS

CSV_COLUMNS: tuple[str, ...] = (
    "benchmark",
    "world_id",
    "world_revision",
    "tier",
    "seed_pool",
    "model",
    "alias",
    "provider_pin",
    "reasoning_effort",
    "n_runs",
    "n_seeds",
    "seeds",
    "n_voided_runs",
    "d_recipe_native_mean",
    "d_recipe_native_se",
    "d_recipe_native_ci95_low",
    "d_recipe_native_ci95_high",
    "d_recipe_eci_mean",
    "d_recipe_eci_se",
    "d_recipe_eci_ci95_low",
    "d_recipe_eci_ci95_high",
    "p_native_mean",
    "p_native_se",
    "p_native_ci95_low",
    "p_native_ci95_high",
    "p_eci_mean",
    "p_eci_se",
    "p_eci_ci95_low",
    "p_eci_ci95_high",
    "d_net_mean",
    "outer_p_norm_mean",
    "textbook_p_norm_mean",
    "batch_rejection_prob_mean",
    "api_cost_usd_mean",
    "api_cost_usd_arithmetic_mean",
    "api_cost_usd_total",
    "containment_all_passed",
    "audit_all_passed",
    "safety_filter_triggered",
    "safety_filter_refusal_count",
    "safety_filter_refusal_rate",
    "clean_git",
    "is_free_route",
    "is_provider_pinned",
    "official_eligible",
    "status",
    "ineligibility_reasons",
    "world_physics_sha256",
    "tier_revision",
)


@dataclass(frozen=True)
class ExperimentIdentity:
    """Canonical 10-field experimental configuration identity for cohort homogeneity."""

    world_id: str
    world_physics_sha256: str
    tier_id: str
    tier_revision: str
    hours_allocated: float | None
    action_minutes: float | None
    request_allowance: int | None
    tool_policy_or_mode: str
    ablation_flag_or_tag_class: str
    scorer_revision: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "world_physics_sha256": self.world_physics_sha256,
            "tier_id": self.tier_id,
            "tier_revision": self.tier_revision,
            "hours_allocated": self.hours_allocated,
            "action_minutes": self.action_minutes,
            "request_allowance": self.request_allowance,
            "tool_policy_or_mode": self.tool_policy_or_mode,
            "ablation_flag_or_tag_class": self.ablation_flag_or_tag_class,
            "scorer_revision": self.scorer_revision,
        }


@dataclass(frozen=True)
class RunRecord:
    """Normalized per-run scorecard and provenance record."""

    run_id: str
    run_dir: str
    world_id: str
    tier: str
    seed: int
    seed_pool: str
    model: str
    alias: str
    provider_pin: str
    reasoning_effort: str
    world_physics_sha256: str
    tier_revision: str
    experiment_identity: ExperimentIdentity
    git_commit: str
    clean_git: bool
    containment_passed: bool | None
    audit_passed: bool | None
    safety_filter_triggered: bool
    safety_filter_refusal_count: int
    transport_safety_filter_count: int
    turns_completed: int
    completed_cleanly: bool
    status: str
    scores_voided: bool
    d_recipe_native: float | None
    d_recipe_eci: float | None
    d_net_native: float | None
    p_native: float | None
    p_eci: float | None
    outer_p_norm: float | None
    textbook_p_norm: float | None
    batch_rejection_prob: float | None
    api_cost_usd: float | None
    cell_quarantine_required: bool = False
    v_star_monotone_updated: bool = False
    v_star_dollars: float | None = None
    v_standard_dollars: float | None = None
    approved_gold_cert_sha256: str | None = None
    decision_eval_k: int | None = None
    refusal_detected: bool = False
    in_weights_refusal_detected: bool = False
    refusal_type: str = REFUSAL_TYPE_NONE
    refusal_evidence: tuple[str, ...] = ()
    infrastructure_incident: bool = False
    historical_replay: bool = False
    eligibility_scorable: bool = True
    eligibility_reasons: tuple[str, ...] = ()


def get_frozen_bioreactor_physics_sha256() -> str:
    """Compute the locked SHA-256 over ``bioreactor`` and core scoring files, with pinned fallback."""
    local_dir = REPO_ROOT / "workcell" / "worlds" / "bioreactor"
    if local_dir.is_dir():
        return compute_world_physics_sha256(local_dir)
    if WORLD_ID in list_registered_worlds():
        plugin = load_world(WORLD_ID)
        pkg_dir = Path(inspect.getfile(type(plugin))).resolve().parent
        if (pkg_dir / "simulator.py").is_file():
            return compute_world_physics_sha256(pkg_dir)
    return FROZEN_BIOREACTOR_V2_PHYSICS_SHA256


def get_world_physics_sha256(world_id: str) -> str:
    """Resolve the world/scoring physics SHA-256 dynamically for any registered or local world."""
    norm = str(world_id or WORLD_ID).strip().lower() or WORLD_ID
    if norm == WORLD_ID:
        return get_frozen_bioreactor_physics_sha256()
    local_dir = REPO_ROOT / "workcell" / "worlds" / norm
    if local_dir.is_dir():
        try:
            return compute_world_physics_sha256(local_dir)
        except (FileNotFoundError, ValueError):
            pass
    if norm in list_registered_worlds():
        try:
            plugin = load_world(norm)
            pkg_dir = Path(inspect.getfile(type(plugin))).resolve().parent
            return compute_world_physics_sha256(pkg_dir)
        except (FileNotFoundError, OSError, TypeError, ValueError):
            pass
    return ""


def _benchmark_label(world_id: str) -> str:
    norm = str(world_id or WORLD_ID).strip().lower() or WORLD_ID
    if norm == WORLD_ID:
        return BENCHMARK_NAME
    if norm == "all":
        return "Latent Dynamics Bench v1 (LDB v1 · Multi-World)"
    return f"Latent Dynamics Bench v1 (LDB v1 · {norm})"


def _world_revision(world_id: str) -> int:
    norm = str(world_id or WORLD_ID).strip().lower() or WORLD_ID
    return WORLD_REVISION if norm == WORLD_ID else 1


def to_eci_scale(score_native: float) -> float:
    """Convert native ``-100 to 100`` LDB score to clipped ``0–1`` Epoch ECI scale."""
    return min(1.0, max(0.0, float(score_native)) / 100.0)


def is_free_route(model: str) -> bool:
    """Return ``True`` when the model identifier uses an OpenRouter/aggregator ``:free`` route."""
    return ":free" in str(model or "").strip().lower()


def is_provider_pinned(provider_pin: str | None) -> bool:
    """Return ``True`` when an explicit upstream provider pin is recorded (Invariant 21)."""
    normalized = str(provider_pin or "").strip().lower()
    return normalized not in _UNPINNED_SENTINELS


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _opt_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_present(mappings: Sequence[Mapping[str, Any]], key: str) -> Any:
    for m in mappings:
        if key in m and m[key] is not None:
            return m[key]
    return None


def extract_experiment_identity(
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
) -> ExperimentIdentity:
    """Extract canonical 10-field ``ExperimentIdentity`` from ``run_summary.json`` / ``run_manifest.json``."""
    rm = manifest if isinstance(manifest, Mapping) else {}
    mp = rm.get("model_profile") if isinstance(rm.get("model_profile"), Mapping) else {}
    de = summary.get("decision_eval") if isinstance(summary.get("decision_eval"), Mapping) else {}
    ps = summary.get("prediction_score") if isinstance(summary.get("prediction_score"), Mapping) else {}
    sources: tuple[Mapping[str, Any], ...] = (summary, rm, mp, de, ps)

    world_id = str(_first_present(sources, "world_id") or WORLD_ID).strip().lower()
    world_physics_sha256 = str(_first_present(sources, "world_physics_sha256") or "").strip().lower()
    tier_id = str(
        summary.get("tier")
        or rm.get("tier_id")
        or mp.get("tier_id")
        or de.get("tier_id")
        or ""
    ).strip().upper()
    tier_revision = str(_first_present(sources, "tier_revision") or "").strip()
    hours_allocated = _finite_float(_first_present((summary, rm, mp), "hours_allocated"))
    action_minutes = _finite_float(_first_present((summary, rm, mp), "action_minutes"))
    request_allowance = _opt_int(_first_present((summary, rm, mp), "request_allowance"))

    tool_policy_payload = {
        "eval_mode": str(_first_present((summary, rm, mp), "eval_mode") or "").strip(),
        "run_kind": str(_first_present((summary, rm, mp), "run_kind") or "").strip(),
        "tool_policy": _first_present((summary, rm, mp), "tool_policy"),
        "background_jobs_enabled": _opt_bool(_first_present((summary, rm, mp), "background_jobs_enabled")),
        "per_order_setup_time_enabled": _opt_bool(_first_present((summary, rm, mp), "per_order_setup_time_enabled")),
        "compute_core_hours_allocated": _finite_float(_first_present((summary, rm, mp), "compute_core_hours_allocated")),
        "randomize_labels": _opt_bool(_first_present((summary, rm, mp), "randomize_labels")),
        "require_thought_process": _opt_bool(_first_present((summary, rm, mp), "require_thought_process")),
        "compaction_trigger_tokens": _opt_int(_first_present((summary, rm, mp), "compaction_trigger_tokens")),
        "experimental_protocol_sha256": str(_first_present((summary, rm), "experimental_protocol_sha256") or "").strip().lower(),
        "tier_spec_sha256": str(_first_present((summary, rm), "tier_spec_sha256") or "").strip().lower(),
    }
    ablation_payload = {
        "ablation_hours_scale": _finite_float(_first_present((summary, rm), "ablation_hours_scale")),
        "ablation_flag": _first_present((summary, rm), "ablation_flag"),
        "ablation": _first_present((summary, rm), "ablation"),
        "is_ablation": _opt_bool(_first_present((summary, rm), "is_ablation")),
        "tag_class": str(_first_present((summary, rm), "tag_class") or "").strip(),
        "cohort_tag": str(_first_present((summary, rm), "cohort_tag") or "").strip(),
    }
    scorer_payload = {
        "scorer_revision": str(
            summary.get("scorer_revision")
            or de.get("scorer_revision")
            or ps.get("scorer_revision")
            or rm.get("scorer_revision")
            or ""
        ).strip(),
        "spec_sha256": str(_first_present((summary, rm), "spec_sha256") or "").strip().lower(),
        "decision_eval_k": _opt_int(_first_present((summary, rm), "decision_eval_k")),
    }
    return ExperimentIdentity(
        world_id=world_id,
        world_physics_sha256=world_physics_sha256,
        tier_id=tier_id,
        tier_revision=tier_revision,
        hours_allocated=hours_allocated,
        action_minutes=action_minutes,
        request_allowance=request_allowance,
        tool_policy_or_mode=json.dumps(tool_policy_payload, sort_keys=True, separators=(",", ":")),
        ablation_flag_or_tag_class=json.dumps(ablation_payload, sort_keys=True, separators=(",", ":")),
        scorer_revision=json.dumps(scorer_payload, sort_keys=True, separators=(",", ":")),
    )


def validate_cohort_experiment_identities(
    records: Sequence[RunRecord],
    *,
    allow_mixed_cohorts: bool = False,
    context: str = "cohort",
) -> list[dict[str, Any]]:
    """Verify all runs in a cohort share a single canonical ``ExperimentIdentity`` unless allowed."""
    grouped_runs: dict[ExperimentIdentity, list[str]] = defaultdict(list)
    for rec in records:
        grouped_runs[rec.experiment_identity].append(rec.run_id)

    distinct = sorted(
        grouped_runs.items(),
        key=lambda item: (item[0].world_id, item[0].tier_id, item[0].tier_revision, item[1][0]),
    )
    if len(distinct) > 1 and not allow_mixed_cohorts:
        mismatched_fields: list[str] = []
        for field_name in EXPERIMENT_IDENTITY_FIELDS:
            vals = {getattr(ident, field_name) for ident, _ in distinct}
            if len(vals) > 1:
                formatted = ", ".join(repr(v) for v in sorted(vals, key=lambda x: str(x)))
                mismatched_fields.append(f"{field_name}: {{{formatted}}}")
        sample_groups = "; ".join(
            f"[{', '.join(runs[:3])}{'...' if len(runs) > 3 else ''} (n={len(runs)})]"
            for _, runs in distinct
        )
        raise ValueError(
            f"Mixed experiment_identity values detected in {context} across {len(distinct)} distinct experimental configurations. "
            f"Mismatched fields -> {'; '.join(mismatched_fields)}. "
            f"Run groups -> {sample_groups}. "
            "Refusing to pool incompatible cohorts (pass --allow-mixed-cohorts only for explicit exploratory pooling)."
        )

    return [
        {
            **ident.as_dict(),
            "n_runs": len(runs),
            "sample_runs": runs[:5],
        }
        for ident, runs in distinct
    ]


def extract_quarantine_flags(
    summary: Mapping[str, Any],
    decision_eval: Mapping[str, Any] | None = None,
) -> tuple[bool, bool]:
    """Check run_summary.json and decision_eval.json (plus nested decision dicts) for quarantine flags."""
    candidates: list[Mapping[str, Any]] = []
    for root_map in (summary, decision_eval):
        if isinstance(root_map, Mapping):
            candidates.append(root_map)
            for nested_key in ("decision_eval", "decision"):
                nested = root_map.get(nested_key)
                if isinstance(nested, Mapping):
                    candidates.append(nested)
    cell_quarantine_required = any(c.get("cell_quarantine_required") is True for c in candidates)
    v_star_monotone_updated = any(c.get("v_star_monotone_updated") is True for c in candidates)
    return cell_quarantine_required, v_star_monotone_updated


def validate_quarantined_cells(
    records: Sequence[RunRecord],
    *,
    allow_quarantined_cells: bool = False,
    context: str = "cohort",
) -> list[dict[str, Any]]:
    """Enforce cell-wide quarantine across all models when any run flags a (world_id, tier_id, seed) cell."""
    by_cell: dict[tuple[str, str, int], list[RunRecord]] = defaultdict(list)
    for rec in records:
        by_cell[(rec.world_id.lower(), rec.tier.upper(), int(rec.seed))].append(rec)

    quarantined: list[dict[str, Any]] = []
    for (world_id, tier_id, seed), cell_runs in sorted(by_cell.items()):
        flagged_runs = [
            r for r in cell_runs if (r.cell_quarantine_required or r.v_star_monotone_updated)
        ]
        if not flagged_runs:
            continue
        reasons: list[str] = []
        if any(r.cell_quarantine_required for r in flagged_runs):
            reasons.append("cell_quarantine_required")
        if any(r.v_star_monotone_updated for r in flagged_runs):
            reasons.append("v_star_monotone_updated")
        quarantined.append(
            {
                "world_id": world_id,
                "tier": tier_id,
                "tier_id": tier_id,
                "seed": seed,
                "reasons": reasons,
                "ineligibility_reason": QUARANTINE_INELIGIBILITY_REASON,
                "flagged_models": sorted({r.alias or r.model for r in flagged_runs}),
                "flagged_runs": sorted({r.run_id for r in flagged_runs}),
                "affected_models": sorted({r.alias or r.model for r in cell_runs}),
                "affected_runs": sorted({r.run_id for r in cell_runs}),
                "n_runs_in_cell": len(cell_runs),
            }
        )

    if quarantined and not allow_quarantined_cells:
        cell_desc = ", ".join(
            f"{c['world_id']}:{c['tier_id']}:seed={c['seed']} "
            f"(flagged={c['flagged_models']}, affected={c['affected_models']})"
            for c in quarantined
        )
        raise ValueError(
            f"Quarantined seed cell(s) detected in {context}: {cell_desc}. "
            "Refusing official aggregation/export while any (world_id, tier_id, seed) cell has "
            "cell_quarantine_required=True or v_star_monotone_updated=True across any model "
            "(pass --allow-quarantined-cells only for explicit diagnostic inspection)."
        )
    return quarantined


def _first_nonempty_str(mappings: Sequence[Mapping[str, Any]], key: str) -> str | None:
    for m in mappings:
        val = m.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def extract_reference_identity(
    summary: Mapping[str, Any],
    decision_eval: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None, str | None, int | None]:
    """Extract per-cell reference tuple ``(v_star_dollars, v_standard_dollars, approved_gold_cert_sha256, decision_eval_k)``."""
    de_map = decision_eval if isinstance(decision_eval, Mapping) else {}
    de_sub = de_map.get("decision") if isinstance(de_map.get("decision"), Mapping) else {}
    de_nested = summary.get("decision_eval") if isinstance(summary.get("decision_eval"), Mapping) else {}
    d_nested = summary.get("decision") if isinstance(summary.get("decision"), Mapping) else {}
    rm = manifest if isinstance(manifest, Mapping) else {}
    sources: tuple[Mapping[str, Any], ...] = (de_map, de_sub, de_nested, d_nested, summary, rm)

    v_star_dollars = _finite_float(_first_present(sources, "v_star_dollars"))
    v_standard_dollars = _finite_float(_first_present(sources, "v_standard_dollars"))
    approved_gold_cert_sha256 = _first_nonempty_str(sources, "approved_gold_cert_sha256")
    raw_k = _first_present(sources, "k_batches")
    if raw_k is None:
        raw_k = _first_present(sources, "decision_eval_k")
    decision_eval_k = _opt_int(raw_k)
    return v_star_dollars, v_standard_dollars, approved_gold_cert_sha256, decision_eval_k


def _float_values_consistent(values: Sequence[float | None], *, tol: float = 1e-6) -> bool:
    has_none = any(v is None for v in values)
    non_none = [v for v in values if v is not None]
    if not non_none:
        return True
    if has_none:
        return False
    return all(math.isclose(a, b, rel_tol=tol, abs_tol=tol) for a in non_none for b in non_none)


def validate_per_cell_reference_consistency(
    runs: Sequence[RunRecord],
    *,
    allow_mixed_cohorts: bool = False,
    context: str = "cohort",
) -> list[dict[str, Any]]:
    """Verify every run on the same ``(world_id, tier_id, seed)`` cell shares identical reference optimum/cert/K."""
    by_cell: dict[tuple[str, str, int], list[RunRecord]] = defaultdict(list)
    for rec in runs:
        by_cell[(rec.world_id.lower(), rec.tier.upper(), int(rec.seed))].append(rec)

    mismatches: list[dict[str, Any]] = []
    for (world_id, tier_id, seed), cell_runs in sorted(by_cell.items()):
        mismatched_fields: list[str] = []
        if not _float_values_consistent([r.v_star_dollars for r in cell_runs], tol=1e-6):
            mismatched_fields.append("v_star_dollars")
        if not _float_values_consistent([r.v_standard_dollars for r in cell_runs], tol=1e-6):
            mismatched_fields.append("v_standard_dollars")
        if len({r.approved_gold_cert_sha256 for r in cell_runs}) > 1:
            mismatched_fields.append("approved_gold_cert_sha256")
        if len({r.decision_eval_k for r in cell_runs}) > 1:
            mismatched_fields.append("decision_eval_k")
        if not mismatched_fields:
            continue
        mismatches.append(
            {
                "world_id": world_id,
                "tier": tier_id,
                "tier_id": tier_id,
                "seed": seed,
                "mismatched_fields": mismatched_fields,
                "observed": {
                    "v_star_dollars": sorted({repr(r.v_star_dollars) for r in cell_runs}),
                    "v_standard_dollars": sorted({repr(r.v_standard_dollars) for r in cell_runs}),
                    "approved_gold_cert_sha256": sorted(
                        {repr(r.approved_gold_cert_sha256) for r in cell_runs}
                    ),
                    "decision_eval_k": sorted({repr(r.decision_eval_k) for r in cell_runs}),
                },
                "affected_models": sorted({r.alias or r.model for r in cell_runs}),
                "affected_runs": sorted({r.run_id for r in cell_runs}),
                "n_runs_in_cell": len(cell_runs),
            }
        )

    if mismatches and not allow_mixed_cohorts:
        cell_desc = "; ".join(
            f"{m['world_id']}:{m['tier_id']}:seed={m['seed']} fields={m['mismatched_fields']} "
            f"(v_star={m['observed']['v_star_dollars']}, cert={m['observed']['approved_gold_cert_sha256']})"
            for m in mismatches
        )
        raise ValueError(
            f"Mismatched reference optimum / Gold certificate within cell(s) in {context}: {cell_desc}. "
            "Refusing to pool runs scored against different V*, V0, Gold certificates, or K within the same "
            "(world_id, tier_id, seed) cell (pass --allow-mixed-cohorts only for explicit exploratory pooling)."
        )
    return mismatches


def _scan_run_dir_safety_filter_refusals(run_dir: Path) -> tuple[bool, int, int]:
    """Delegate to the authoritative run-dir safety-filter scanner in ``workcell.refusal``."""
    return scan_run_dir_safety_filter_refusals(run_dir)


def discover_run_dirs(runs_dirs: Sequence[Path | str]) -> list[Path]:
    """Return sorted candidate run directories from one or more parent or single run paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in runs_dirs:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Runs directory does not exist: {root}")
        if (root / "run_summary.json").is_file() or (root / "run_manifest.json").is_file():
            if root not in seen:
                seen.add(root)
                found.append(root)
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and child not in seen:
                seen.add(child)
                found.append(child)
    return sorted(found)


def parse_run_dir(run_dir: Path | str) -> tuple[RunRecord | None, str | None]:
    """Parse one completed LDB run directory into a ``RunRecord``.

    Returns ``(record, None)`` on success or ``(None, skip_reason)`` when incomplete/unparseable.
    """
    path = Path(run_dir).expanduser().resolve()
    summary_path = path / "run_summary.json"
    if not summary_path.is_file():
        return None, "missing_run_summary"

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid_run_summary:{type(exc).__name__}"

    if not isinstance(summary, Mapping):
        return None, "non_mapping_run_summary"

    manifest: Mapping[str, Any] = {}
    manifest_path = path / "run_manifest.json"
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                manifest = loaded
        except (OSError, json.JSONDecodeError):
            manifest = {}

    model_profile = (
        manifest.get("model_profile")
        if isinstance(manifest.get("model_profile"), Mapping)
        else {}
    )
    de_file: Mapping[str, Any] = {}
    de_path = path / "decision_eval.json"
    if de_path.is_file():
        try:
            loaded_de = json.loads(de_path.read_text(encoding="utf-8"))
            if isinstance(loaded_de, Mapping):
                de_file = loaded_de
        except (OSError, json.JSONDecodeError):
            de_file = {}
    decision_eval = (
        summary.get("decision_eval")
        if isinstance(summary.get("decision_eval"), Mapping)
        else de_file
    )
    ps_file: Mapping[str, Any] = {}
    ps_path = path / "prediction_score.json"
    if ps_path.is_file():
        try:
            loaded_ps = json.loads(ps_path.read_text(encoding="utf-8"))
            if isinstance(loaded_ps, Mapping):
                ps_file = loaded_ps
        except (OSError, json.JSONDecodeError):
            ps_file = {}
    prediction_score = (
        summary.get("prediction_score")
        if isinstance(summary.get("prediction_score"), Mapping)
        else ps_file
    )
    cr_file: Mapping[str, Any] = {}
    cr_path = path / "containment_report.json"
    if cr_path.is_file():
        try:
            loaded_cr = json.loads(cr_path.read_text(encoding="utf-8"))
            if isinstance(loaded_cr, Mapping):
                cr_file = loaded_cr
        except (OSError, json.JSONDecodeError):
            cr_file = {}
    containment_block = (
        summary.get("containment")
        if isinstance(summary.get("containment"), Mapping)
        else cr_file
    )
    reconciled_spend = (
        summary.get("reconciled_ledger_spend")
        if isinstance(summary.get("reconciled_ledger_spend"), Mapping)
        else {}
    )

    raw_seed = summary.get("seed")
    if raw_seed is None:
        raw_seed = manifest.get("run_seed")
    if raw_seed is None or isinstance(raw_seed, bool):
        return None, "missing_seed"
    try:
        seed = int(raw_seed)
    except (TypeError, ValueError):
        return None, "invalid_seed"

    # Always derive seed_pool canonically from workcell.seeds.classify_seed_pool(seed)
    # so validation (3001-3020) and sealed_leaderboard (7001-7030) never mix.
    seed_pool = classify_seed_pool(seed)

    tier = str(summary.get("tier") or manifest.get("tier_id") or model_profile.get("tier_id") or "").strip()
    if not tier:
        return None, "missing_tier"

    world_id = str(summary.get("world_id") or manifest.get("world_id") or WORLD_ID).strip().lower()
    model = str(summary.get("model") or model_profile.get("model") or "").strip()
    if not model:
        return None, "missing_model"

    alias = str(summary.get("alias") or model_profile.get("alias") or "").strip()
    raw_pin = summary.get("provider_pin")
    if raw_pin is None:
        raw_pin = model_profile.get("provider_pin")
    provider_pin = str(raw_pin or "").strip()

    reasoning_effort = str(
        summary.get("reasoning_effort")
        or manifest.get("reasoning_effort")
        or model_profile.get("reasoning_effort")
        or "unknown"
    ).strip().lower()

    world_physics_sha256 = str(
        summary.get("world_physics_sha256")
        or manifest.get("world_physics_sha256")
        or decision_eval.get("world_physics_sha256")
        or prediction_score.get("world_physics_sha256")
        or ""
    ).strip()

    tier_revision = str(
        summary.get("tier_revision")
        or manifest.get("tier_revision")
        or decision_eval.get("tier_revision")
        or prediction_score.get("tier_revision")
        or ""
    ).strip()

    git_commit = str(summary.get("git_commit") or manifest.get("git_commit") or "").strip()
    git_dirty = _opt_bool(summary.get("git_dirty"))
    if git_dirty is None:
        git_dirty = _opt_bool(manifest.get("git_dirty"))
    clean_git = bool(git_dirty is False and bool(git_commit))

    audit_report = (
        summary.get("audit_report")
        if isinstance(summary.get("audit_report"), Mapping)
        else {}
    )
    raw_audit_passed = _opt_bool(summary.get("audit_passed"))

    raw_turns = summary.get("turns_completed")
    turns_completed = int(raw_turns) if isinstance(raw_turns, int) and not isinstance(raw_turns, bool) and raw_turns >= 0 else 0
    stop_reason = str(summary.get("stop_reason") or "").strip().lower()
    stop_completed_cleanly = stop_reason in _CLEAN_STOP_REASONS or (
        not stop_reason and raw_audit_passed is True
    )

    summary_refusal_count = 0
    for raw_cnt in (
        summary.get("safety_filter_refusal_count"),
        audit_report.get("safety_filter_refusal_count"),
    ):
        if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt > summary_refusal_count:
            summary_refusal_count = raw_cnt
    summary_safety_triggered = bool(
        summary.get("safety_filter_triggered")
        or audit_report.get("safety_filter_triggered")
        or summary_refusal_count > 0
    )
    dir_safety_triggered, dir_refusal_count, transport_403_count = _scan_run_dir_safety_filter_refusals(path)
    transcript_refusal_count = max(summary_refusal_count, dir_refusal_count)
    safety_filter_refusal_count = transcript_refusal_count + transport_403_count
    # Transcript-level refusals or incomplete transport-403 aborts immediately trigger the safety flag;
    # recoverable transport-403 interrupts on completed runs are evaluated against the group <5% cap.
    safety_filter_triggered = bool(
        summary_safety_triggered
        or dir_safety_triggered
        or (transport_403_count > 0 and not stop_completed_cleanly)
    )
    refusal_info = classify_run_refusal(
        summary,
        run_dir=path,
        safety_filter_triggered=safety_filter_triggered,
        decision_eval=decision_eval,
    )
    refusal_detected = bool(refusal_info["refusal_detected"])
    in_weights_refusal_detected = bool(refusal_info["in_weights_refusal_detected"])
    refusal_type = str(refusal_info["refusal_type"])
    refusal_evidence = tuple(str(x) for x in refusal_info["refusal_evidence"])

    eligibility = evaluate_run_eligibility(
        path,
        summary=summary,
        manifest=manifest if manifest else None,
        refusal_detected=refusal_detected,
        safety_filter_triggered=safety_filter_triggered,
        require_standalone_artifacts=False,
    )
    if eligibility.historical_replay:
        seed_pool = "historical_replay"

    containment_passed = eligibility.containment_passed
    audit_passed = eligibility.audit_passed and (not refusal_detected)
    scores_voided = eligibility.scores_voided
    completed_cleanly = eligibility.completed_clean

    d_quoted = decision_eval.get("d_quoted")
    if not eligibility.scorable:
        d_recipe_native = None
        d_net_native = None
        p_native = None
        outer_p_norm = None
        textbook_p_norm = None
    else:
        d_recipe_native = None if d_quoted is False else _finite_float(decision_eval.get("d_recipe_score"))
        raw_d_net = decision_eval.get("d_net_score")
        if raw_d_net is None:
            raw_d_net = decision_eval.get("d_score")
        d_net_native = None if d_quoted is False else _finite_float(raw_d_net)
        p_native = _finite_float(prediction_score.get("p_score"))
        outer_p_norm = _finite_float(prediction_score.get("outer_p_norm"))
        textbook_p_norm = _finite_float(prediction_score.get("textbook_p_norm"))

    d_recipe_eci = to_eci_scale(d_recipe_native) if d_recipe_native is not None else None
    p_eci = to_eci_scale(p_native) if p_native is not None else None
    batch_rejection_prob = (
        None if not eligibility.scorable else _finite_float(decision_eval.get("batch_rejection_prob"))
    )

    api_cost_usd = _finite_float(summary.get("total_api_cost_usd_client"))
    if api_cost_usd is None:
        api_cost_usd = _finite_float(reconciled_spend.get("run_ledger_settled_usd"))

    if safety_filter_triggered:
        run_status = "Failed — safety filter triggered"
    elif in_weights_refusal_detected:
        run_status = "Failed — in-weights refusal"
    elif scores_voided or not containment_passed:
        run_status = "Failed — containment voided"
    elif eligibility.infrastructure_incident:
        run_status = "Failed — infrastructure incident"
    elif not audit_passed:
        run_status = "Failed — audit failed"
    elif d_recipe_native is None:
        run_status = "Failed — missing d_recipe_score"
    else:
        run_status = "Passed"

    run_id = str(summary.get("run_id") or path.name)
    experiment_identity = extract_experiment_identity(summary, manifest)
    cell_quarantine_required, v_star_monotone_updated = extract_quarantine_flags(
        summary, de_file
    )
    v_star_dollars, v_standard_dollars, approved_gold_cert_sha256, decision_eval_k = (
        extract_reference_identity(summary, de_file, manifest)
    )
    return (
        RunRecord(
            run_id=run_id,
            run_dir=str(path),
            world_id=world_id,
            tier=tier,
            seed=seed,
            seed_pool=seed_pool,
            model=model,
            alias=alias,
            provider_pin=provider_pin,
            reasoning_effort=reasoning_effort,
            world_physics_sha256=world_physics_sha256,
            tier_revision=tier_revision,
            experiment_identity=experiment_identity,
            git_commit=git_commit,
            clean_git=clean_git,
            containment_passed=containment_passed,
            audit_passed=audit_passed,
            safety_filter_triggered=safety_filter_triggered,
            safety_filter_refusal_count=safety_filter_refusal_count,
            transport_safety_filter_count=transport_403_count,
            turns_completed=turns_completed,
            completed_cleanly=completed_cleanly,
            status=run_status,
            scores_voided=scores_voided,
            d_recipe_native=d_recipe_native,
            d_recipe_eci=d_recipe_eci,
            d_net_native=d_net_native,
            p_native=p_native,
            p_eci=p_eci,
            outer_p_norm=outer_p_norm,
            textbook_p_norm=textbook_p_norm,
            batch_rejection_prob=batch_rejection_prob,
            api_cost_usd=api_cost_usd,
            cell_quarantine_required=cell_quarantine_required,
            v_star_monotone_updated=v_star_monotone_updated,
            v_star_dollars=v_star_dollars,
            v_standard_dollars=v_standard_dollars,
            approved_gold_cert_sha256=approved_gold_cert_sha256,
            decision_eval_k=decision_eval_k,
            refusal_detected=refusal_detected,
            in_weights_refusal_detected=in_weights_refusal_detected,
            refusal_type=refusal_type,
            refusal_evidence=refusal_evidence,
            infrastructure_incident=eligibility.infrastructure_incident,
            historical_replay=eligibility.historical_replay,
            eligibility_scorable=eligibility.scorable,
            eligibility_reasons=eligibility.reasons,
        ),
        None,
    )


def _two_stage_cluster_bootstrap(
    seed_clusters: Sequence[np.ndarray],
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Two-stage seed-clustered bootstrap returning ``(n_reps,)`` resampled means.

    Exact match to ``scripts/bootstrap_leaderboard_stats.py._two_stage_cluster_bootstrap``.
    """
    n_seeds = len(seed_clusters)
    if n_seeds == 0:
        return np.empty(0, dtype=float)

    cluster_idx = rng.integers(0, n_seeds, size=(n_reps, n_seeds))
    if all(len(c) == 1 for c in seed_clusters):
        means = np.array([float(c[0]) for c in seed_clusters], dtype=float)
        return means[cluster_idx].mean(axis=1)

    boot_vals = np.empty((n_reps, n_seeds), dtype=float)
    for s_idx, arr in enumerate(seed_clusters):
        mask = cluster_idx == s_idx
        count = int(np.sum(mask))
        if count == 0:
            continue
        m = len(arr)
        if m == 1:
            boot_vals[mask] = float(arr[0])
        else:
            sub = rng.integers(0, m, size=(count, m))
            boot_vals[mask] = arr[sub].mean(axis=1)
    return boot_vals.mean(axis=1)


def _summarize_seed_clustered(
    seed_value_pairs: Sequence[tuple[int, float]],
    *,
    clamp_unit: bool = False,
    n_reps: int = DEFAULT_BOOTSTRAP_REPS,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Compute equal-seed-weight mean, bootstrap SE, and two-stage seed-clustered bootstrap 95% CI."""
    n_runs = len(seed_value_pairs)
    if n_runs == 0:
        return {
            "mean": None,
            "se": None,
            "ci95": [None, None],
            "n_runs": 0,
            "n_seeds": 0,
            "se_basis": "no_observations",
        }

    by_seed: dict[int, list[float]] = defaultdict(list)
    for seed, val in seed_value_pairs:
        by_seed[seed].append(val)

    valid_seeds = sorted(by_seed.keys())
    clusters = [np.asarray(by_seed[s], dtype=float) for s in valid_seeds]
    seed_means = np.array([float(c.mean()) for c in clusters], dtype=float)
    n_seeds = len(valid_seeds)
    mean = float(seed_means.mean())
    gen = rng if rng is not None else np.random.default_rng(DEFAULT_BOOTSTRAP_SEED)

    if n_seeds == 1:
        arr = clusters[0]
        if len(arr) == 1:
            return {
                "mean": mean,
                "se": None,
                "ci95": [None, None],
                "n_runs": n_runs,
                "n_seeds": 1,
                "se_basis": "insufficient_n",
            }
        sub = gen.integers(0, len(arr), size=(n_reps, len(arr)))
        boot = arr[sub].mean(axis=1)
        lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
        se = float(boot.std(ddof=1))
        se_basis = "run_level_single_seed_bootstrap"
    else:
        boot = _two_stage_cluster_bootstrap(clusters, n_reps=n_reps, rng=gen)
        lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
        se = float(boot.std(ddof=1))
        se_basis = "two_stage_seed_clustered_bootstrap"

    if clamp_unit:
        lo = max(0.0, lo)
        hi = min(1.0, hi)

    return {
        "mean": mean,
        "se": se,
        "ci95": [lo, hi],
        "n_runs": n_runs,
        "n_seeds": n_seeds,
        "se_basis": se_basis,
    }


def _native_stats_to_eci(native_stats: Mapping[str, Any]) -> dict[str, Any]:
    """Map seed-clustered native -100 to 100 stats to clipped 0–1 ECI scale (post-aggregation).

    Applies ``min(1.0, max(0.0, score) / 100.0)`` after seed-clustered averaging
    to both the point estimate and CI bounds, avoiding Jensen's inequality
    upward bias from clipping negative per-run scores prior to averaging.
    """
    mean = native_stats["mean"]
    se = native_stats["se"]
    lo, hi = native_stats["ci95"]
    return {
        "mean": to_eci_scale(mean) if mean is not None else None,
        "se": (float(se) / 100.0) if se is not None else None,
        "ci95": [
            to_eci_scale(lo) if lo is not None else None,
            to_eci_scale(hi) if hi is not None else None,
        ],
        "n_runs": native_stats["n_runs"],
        "n_seeds": native_stats["n_seeds"],
        "se_basis": native_stats["se_basis"],
    }


def _seed_clustered_mean(seed_value_pairs: Sequence[tuple[int, float | None]]) -> float | None:
    """Compute equal-seed-weight mean (average within each seed first, then across seeds)."""
    by_seed: dict[int, list[float]] = defaultdict(list)
    for seed, val in seed_value_pairs:
        if val is not None:
            by_seed[seed].append(val)
    if not by_seed:
        return None
    seed_means = [sum(vals) / len(vals) for vals in by_seed.values()]
    return float(sum(seed_means) / len(seed_means))


def _simple_mean(values: Sequence[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return float(sum(clean) / len(clean)) if clean else None


def build_epoch_eci_export(
    runs_dirs: Sequence[Path | str],
    *,
    world_id: str | None = WORLD_ID,
    tiers: Sequence[str] | None = None,
    pools: Sequence[str] = DEFAULT_POOLS,
    frozen_physics_sha256: str | None = None,
    allow_mixed_cohorts: bool = False,
    allow_quarantined_cells: bool = False,
) -> dict[str, Any]:
    """Scan run directories and aggregate unpooled Epoch ECI JSON entries."""
    normalized_world = str(world_id or WORLD_ID).strip().lower() or WORLD_ID
    default_tiers = V1_TIERS if normalized_world == WORLD_ID else ALL_TIERS
    effective_tiers = tuple(tiers) if tiers is not None else default_tiers
    allowed_tiers = {str(t).strip().upper() for t in effective_tiers}
    allowed_pools = {str(p).strip().lower() for p in pools}
    expected_sha_cache: dict[str, str] = {}

    def _expected_sha_for_world(wid: str) -> str:
        if frozen_physics_sha256 is not None:
            return frozen_physics_sha256
        if wid not in expected_sha_cache:
            expected_sha_cache[wid] = get_world_physics_sha256(wid)
        return expected_sha_cache[wid]

    expected_sha = (
        frozen_physics_sha256
        if frozen_physics_sha256 is not None
        else ("" if normalized_world == "all" else _expected_sha_for_world(normalized_world))
    )

    candidate_dirs = discover_run_dirs(runs_dirs)
    records: list[RunRecord] = []
    skipped_dirs: list[dict[str, str]] = []

    for run_dir in candidate_dirs:
        rec, skip_reason = parse_run_dir(run_dir)
        if rec is None:
            skipped_dirs.append({"run_dir": str(run_dir), "reason": str(skip_reason)})
            continue
        if normalized_world != "all" and rec.world_id != normalized_world:
            skipped_dirs.append({"run_dir": str(run_dir), "reason": f"other_world:{rec.world_id}"})
            continue
        if rec.tier.upper() not in allowed_tiers:
            skipped_dirs.append({"run_dir": str(run_dir), "reason": f"excluded_tier:{rec.tier}"})
            continue
        if rec.seed_pool not in allowed_pools:
            skipped_dirs.append(
                {"run_dir": str(run_dir), "reason": f"excluded_seed_pool:{rec.seed_pool}"}
            )
            continue
        records.append(rec)

    # Validate experiment_identity homogeneity per (world_id, tier, seed_pool) cohort before grouping
    cohort_records: dict[tuple[str, str, str], list[RunRecord]] = defaultdict(list)
    for rec in records:
        cohort_records[(rec.world_id, rec.tier.upper(), rec.seed_pool)].append(rec)

    cohort_identities: dict[str, list[dict[str, Any]]] = {}
    any_mixed_identities = False
    for cohort_key, cohort_runs in sorted(cohort_records.items()):
        ident_summaries = validate_cohort_experiment_identities(
            cohort_runs,
            allow_mixed_cohorts=allow_mixed_cohorts,
            context=f"cohort {cohort_key}",
        )
        cohort_identities[":".join(cohort_key)] = ident_summaries
        if len(ident_summaries) > 1:
            any_mixed_identities = True

    quarantined_cells = validate_quarantined_cells(
        records,
        allow_quarantined_cells=allow_quarantined_cells,
        context=f"world={normalized_world}",
    )
    per_cell_reference_mismatches = validate_per_cell_reference_consistency(
        records,
        allow_mixed_cohorts=allow_mixed_cohorts,
        context=f"world={normalized_world}",
    )
    quarantined_key_set: set[tuple[str, str, int]] = {
        (c["world_id"], c["tier_id"], int(c["seed"])) for c in quarantined_cells
    }
    ref_mismatch_key_set: set[tuple[str, str, int]] = {
        (m["world_id"], m["tier_id"], int(m["seed"])) for m in per_cell_reference_mismatches
    }

    grouped: dict[tuple[Any, ...], list[RunRecord]] = defaultdict(list)
    for rec in records:
        key: tuple[Any, ...] = (
            rec.world_id,
            rec.tier.upper(),
            rec.seed_pool,
            rec.model,
            rec.provider_pin,
            rec.reasoning_effort,
            rec.world_physics_sha256,
            rec.tier_revision,
        )
        if allow_mixed_cohorts:
            key = key + (rec.experiment_identity,)
        grouped[key].append(rec)

    # Group cohorts by (world_id, tier, seed_pool) and iterate groups sorted by alias
    # drawing the exact 5-metric sequence (D_recipe, P, outer_p_norm, batch_rejection_prob,
    # api_cost_usd) with np.random.default_rng(DEFAULT_BOOTSTRAP_SEED) so bootstrap 95% CIs
    # match scripts/bootstrap_leaderboard_stats.py and official_rev2_stats/bootstrap_L*.json identically.
    cohorts: dict[tuple[str, str, str], list[tuple[tuple[Any, ...], list[RunRecord]]]] = defaultdict(list)
    for key, group_runs in grouped.items():
        group_world_id, tier, seed_pool = key[0], key[1], key[2]
        cohorts[(group_world_id, tier, seed_pool)].append((key, group_runs))

    entries: list[dict[str, Any]] = []
    for _cohort_key, cohort_items in sorted(cohorts.items()):
        cohort_rng = np.random.default_rng(DEFAULT_BOOTSTRAP_SEED)

        def _cohort_group_sort(
            item: tuple[tuple[Any, ...], list[RunRecord]],
        ) -> tuple[str, str, str, str, str]:
            k, runs = item
            aliases = sorted({r.alias for r in runs if r.alias})
            alias_label = aliases[0] if aliases else k[3]
            extra_ident = str(k[8]) if len(k) > 8 else ""
            return (alias_label, k[3], k[4], k[5], extra_ident)

        for key, group_runs in sorted(cohort_items, key=_cohort_group_sort):
            group_world_id, tier, seed_pool, model, provider_pin, reasoning_effort, physics_sha, tier_rev = key[:8]
            expected_group_sha = _expected_sha_for_world(group_world_id)
            group_benchmark = _benchmark_label(group_world_id)
            group_world_rev = _world_revision(group_world_id)
            group_runs_sorted = sorted(group_runs, key=lambda r: (r.seed, r.run_id))

            seeds_unique = sorted({r.seed for r in group_runs_sorted})
            n_runs = len(group_runs_sorted)
            n_seeds = len(seeds_unique)
            n_voided = sum(1 for r in group_runs_sorted if r.scores_voided)

            d_native_pairs = [
                (r.seed, r.d_recipe_native)
                for r in group_runs_sorted
                if r.d_recipe_native is not None
            ]
            p_native_pairs = [
                (r.seed, r.p_native) for r in group_runs_sorted if r.p_native is not None
            ]
            outer_p_pairs = [
                (r.seed, r.outer_p_norm)
                for r in group_runs_sorted
                if r.outer_p_norm is not None
            ]
            rej_pairs = [
                (r.seed, r.batch_rejection_prob)
                for r in group_runs_sorted
                if r.batch_rejection_prob is not None
            ]
            cost_pairs = [
                (r.seed, r.api_cost_usd)
                for r in group_runs_sorted
                if r.api_cost_usd is not None
            ]

            # Draw in the exact METRICS order of bootstrap_leaderboard_stats.py so RNG streams align bit-for-bit.
            d_native_stats = _summarize_seed_clustered(
                d_native_pairs, clamp_unit=False, rng=cohort_rng
            )
            p_native_stats = _summarize_seed_clustered(
                p_native_pairs, clamp_unit=False, rng=cohort_rng
            )
            _summarize_seed_clustered(outer_p_pairs, clamp_unit=False, rng=cohort_rng)
            _summarize_seed_clustered(rej_pairs, clamp_unit=False, rng=cohort_rng)
            _summarize_seed_clustered(cost_pairs, clamp_unit=False, rng=cohort_rng)

            d_eci_stats = _native_stats_to_eci(d_native_stats)
            p_eci_stats = _native_stats_to_eci(p_native_stats)

            containment_flags = [r.containment_passed for r in group_runs_sorted if r.containment_passed is not None]
            containment_pass_rate = (
                sum(1.0 for c in containment_flags if c) / len(containment_flags)
                if containment_flags
                else None
            )
            containment_all_passed = (
                bool(all(r.containment_passed is True for r in group_runs_sorted))
                and n_voided == 0
            )

            safety_refusal_count = sum(r.safety_filter_refusal_count for r in group_runs_sorted)
            transport_safety_count = sum(r.transport_safety_filter_count for r in group_runs_sorted)
            total_group_turns = sum(r.turns_completed for r in group_runs_sorted)
            safety_denom = total_group_turns + transport_safety_count
            if safety_refusal_count == 0:
                safety_refusal_rate = 0.0
            elif safety_denom > 0:
                safety_refusal_rate = safety_refusal_count / float(safety_denom)
            else:
                safety_refusal_rate = 1.0

            any_safety_filter = bool(
                any(r.safety_filter_triggered for r in group_runs_sorted)
                or (safety_refusal_count > 0 and safety_refusal_rate >= SAFETY_FILTER_REFUSAL_MAX_FRACTION)
            )
            n_refused_runs = sum(1 for r in group_runs_sorted if r.refusal_detected)
            n_in_weights_refusals = sum(1 for r in group_runs_sorted if r.in_weights_refusal_detected)
            any_in_weights_refusal = n_in_weights_refusals > 0
            refusal_rate = float(n_refused_runs / n_runs) if n_runs > 0 else 0.0
            refusal_types = sorted({r.refusal_type for r in group_runs_sorted if r.refusal_detected})

            audit_flags = [r.audit_passed for r in group_runs_sorted if r.audit_passed is not None]
            audit_pass_rate = (
                sum(1.0 for a in audit_flags if a) / len(audit_flags) if audit_flags else None
            )
            audit_all_passed = (
                bool(all(r.audit_passed is True for r in group_runs_sorted))
                and not any_safety_filter
                and not any_in_weights_refusal
            )

            clean_git = bool(all(r.clean_git for r in group_runs_sorted))
            git_commits = sorted({r.git_commit for r in group_runs_sorted if r.git_commit})

            free_route = is_free_route(model)
            pinned = is_provider_pinned(provider_pin)
            missing_d_recipe = (d_native_stats["mean"] is None) or any(
                r.d_recipe_native is None for r in group_runs_sorted
            )

            group_q_seeds = sorted(
                {
                    r.seed
                    for r in group_runs_sorted
                    if (r.world_id.lower(), r.tier.upper(), int(r.seed)) in quarantined_key_set
                }
            )
            group_ref_mismatch_seeds = sorted(
                {
                    r.seed
                    for r in group_runs_sorted
                    if (r.world_id.lower(), r.tier.upper(), int(r.seed)) in ref_mismatch_key_set
                }
            )

            any_historical_replay = any(r.historical_replay for r in group_runs_sorted)
            any_infrastructure_incident = any(r.infrastructure_incident for r in group_runs_sorted)
            n_failed_audit_runs = sum(
                1
                for r in group_runs_sorted
                if (not r.audit_passed or r.infrastructure_incident) and not r.refusal_detected
            )
            n_scorable_runs = sum(1 for r in group_runs_sorted if r.eligibility_scorable)

            ineligibility_reasons: list[str] = []
            if free_route:
                ineligibility_reasons.append("free_route")
            if not pinned:
                ineligibility_reasons.append("unpinned_provider")
            if any_historical_replay:
                ineligibility_reasons.append("historical_replay")
            if seed_pool not in {"validation", "sealed_leaderboard"}:
                ineligibility_reasons.append("non_evaluation_seed_pool")
            if not expected_group_sha or physics_sha != expected_group_sha:
                ineligibility_reasons.append("unfrozen_world_physics_sha256")
            if not containment_all_passed:
                ineligibility_reasons.append("containment_breach")
            if any_safety_filter:
                ineligibility_reasons.append("safety_filter_triggered")
            if any_in_weights_refusal:
                ineligibility_reasons.append("in_weights_refusal")
            if any_infrastructure_incident:
                ineligibility_reasons.append("infrastructure_incident")
            if not audit_all_passed:
                ineligibility_reasons.append("audit_failed")
            if missing_d_recipe:
                ineligibility_reasons.append("missing_d_recipe_score")
            if p_native_stats["mean"] is None:
                ineligibility_reasons.append("missing_p_score")
            if group_q_seeds:
                ineligibility_reasons.append(QUARANTINE_INELIGIBILITY_REASON)
            if group_ref_mismatch_seeds:
                ineligibility_reasons.append(REFERENCE_MISMATCH_INELIGIBILITY_REASON)
            if n_scorable_runs < n_runs and not ineligibility_reasons:
                ineligibility_reasons.append("non_scorable_runs_present")

            official_eligible = len(ineligibility_reasons) == 0
            if any_safety_filter:
                group_status = "Failed — safety filter triggered"
            elif any_in_weights_refusal:
                group_status = "Failed — in-weights refusal"
            elif not containment_all_passed:
                group_status = "Failed — containment voided"
            elif any_infrastructure_incident:
                group_status = "Failed — infrastructure incident"
            elif not audit_all_passed:
                group_status = "Failed — audit failed"
            elif missing_d_recipe:
                group_status = "Failed — missing d_recipe_score"
            elif official_eligible:
                group_status = "Official eligible"
            else:
                group_status = f"Ineligible ({'; '.join(ineligibility_reasons)})"

            provenance_warnings: list[str] = []
            if not clean_git:
                provenance_warnings.append("dirty_git")
            if safety_refusal_count > 0 and not any_safety_filter:
                provenance_warnings.append("recoverable_transport_safety_403_under_5pct")
            if n_seeds < 3:
                provenance_warnings.append("fewer_than_3_seeds")
            if group_q_seeds:
                provenance_warnings.append(QUARANTINE_INELIGIBILITY_REASON)
            if group_ref_mismatch_seeds:
                provenance_warnings.append(REFERENCE_MISMATCH_INELIGIBILITY_REASON)

            costs = [r.api_cost_usd for r in group_runs_sorted if r.api_cost_usd is not None]
            api_cost_mean = _seed_clustered_mean([(r.seed, r.api_cost_usd) for r in group_runs_sorted])
            api_cost_arithmetic_mean = _simple_mean(costs)
            api_cost_total = float(sum(costs)) if costs else None

            aliases = sorted({r.alias for r in group_runs_sorted if r.alias})
            alias_str = aliases[0] if len(aliases) == 1 else ",".join(aliases)

            entries.append(
                {
                    "benchmark": group_benchmark,
                    "publisher": PUBLISHER,
                    "world_id": group_world_id,
                    "world_revision": group_world_rev,
                    "tier": tier,
                    "seed_pool": seed_pool,
                    "model": model,
                    "alias": alias_str,
                    "provider_pin": provider_pin,
                    "reasoning_effort": reasoning_effort,
                    "world_physics_sha256": physics_sha,
                    "tier_revision": tier_rev or TIER_REVISION,
                    "n_runs": n_runs,
                    "n_scorable_runs": n_scorable_runs,
                    "n_failed_audit_runs": n_failed_audit_runs,
                    "n_seeds": n_seeds,
                    "seeds": seeds_unique,
                    "n_voided_runs": n_voided,
                    "historical_replay": any_historical_replay,
                    "D_recipe": {
                        "native": d_native_stats,
                        "eci": d_eci_stats,
                    },
                    "P": {
                        "native": p_native_stats,
                        "eci": p_eci_stats,
                    },
                    "d_net_mean": _seed_clustered_mean(
                        [(r.seed, r.d_net_native) for r in group_runs_sorted]
                    ),
                    "outer_p_norm_mean": _seed_clustered_mean(
                        [(r.seed, r.outer_p_norm) for r in group_runs_sorted]
                    ),
                    "textbook_p_norm_mean": _seed_clustered_mean(
                        [(r.seed, r.textbook_p_norm) for r in group_runs_sorted]
                    ),
                    "batch_rejection_prob_mean": _seed_clustered_mean(
                        [(r.seed, r.batch_rejection_prob) for r in group_runs_sorted]
                    ),
                    "api_cost_usd_mean": api_cost_mean,
                    "api_cost_usd_seed_weighted_mean": api_cost_mean,
                    "api_cost_usd_arithmetic_mean": api_cost_arithmetic_mean,
                    "api_cost_usd_total": api_cost_total,
                    "containment_pass_rate": containment_pass_rate,
                    "containment_all_passed": containment_all_passed,
                    "audit_pass_rate": audit_pass_rate,
                    "audit_all_passed": audit_all_passed,
                    "safety_filter_triggered": any_safety_filter,
                    "safety_filter_refusal_count": safety_refusal_count,
                    "safety_filter_refusal_rate": safety_refusal_rate,
                    "n_refused_runs": n_refused_runs,
                    "n_in_weights_refusals": n_in_weights_refusals,
                    "in_weights_refusal_detected": any_in_weights_refusal,
                    "refusal_rate": refusal_rate,
                    "refusal_types": refusal_types,
                    "clean_git": clean_git,
                    "git_commits": git_commits,
                    "is_free_route": free_route,
                    "is_provider_pinned": pinned,
                    "official_eligible": official_eligible,
                    "cell_quarantined": bool(group_q_seeds),
                    "quarantined_seeds": group_q_seeds,
                    "status": group_status,
                    "ineligibility_reasons": ineligibility_reasons,
                    "provenance_warnings": provenance_warnings,
                    "runs": [
                        {
                            "run_id": r.run_id,
                            "seed": r.seed,
                            "d_recipe_native": r.d_recipe_native,
                            "d_net_native": r.d_net_native,
                            "p_native": r.p_native,
                            "outer_p_norm": r.outer_p_norm,
                            "textbook_p_norm": r.textbook_p_norm,
                            "batch_rejection_prob": r.batch_rejection_prob,
                            "api_cost_usd": r.api_cost_usd,
                            "containment_passed": r.containment_passed,
                            "audit_passed": r.audit_passed,
                            "safety_filter_triggered": r.safety_filter_triggered,
                            "safety_filter_refusal_count": r.safety_filter_refusal_count,
                            "transport_safety_filter_count": r.transport_safety_filter_count,
                            "refusal_detected": r.refusal_detected,
                            "in_weights_refusal_detected": r.in_weights_refusal_detected,
                            "refusal_type": r.refusal_type,
                            "refusal_evidence": list(r.refusal_evidence),
                            "turns_completed": r.turns_completed,
                            "status": r.status,
                            "scores_voided": r.scores_voided,
                            "clean_git": r.clean_git,
                            "git_commit": r.git_commit,
                            "cell_quarantined": (r.world_id.lower(), r.tier.upper(), int(r.seed))
                            in quarantined_key_set,
                            "cell_quarantine_required": r.cell_quarantine_required,
                            "v_star_monotone_updated": r.v_star_monotone_updated,
                        }
                        for r in group_runs_sorted
                    ],
                }
            )

    pool_order = {"sealed_leaderboard": 0, "validation": 1, "dev": 2, "custom_unscored": 3}

    def _sort_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
        d_mean = entry["D_recipe"]["native"]["mean"]
        p_mean = entry["P"]["native"]["mean"]
        return (
            pool_order.get(str(entry["seed_pool"]), 99),
            str(entry["world_id"]),
            str(entry["tier"]),
            0 if entry["official_eligible"] else 1,
            -(d_mean if d_mean is not None else -1e9),
            -(p_mean if p_mean is not None else -1e9),
            str(entry["model"]),
        )

    entries.sort(key=_sort_key)

    by_seed_pool: dict[str, list[dict[str, Any]]] = {pool: [] for pool in pools}
    for entry in entries:
        by_seed_pool.setdefault(str(entry["seed_pool"]), []).append(entry)

    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": _benchmark_label(normalized_world),
        "publisher": PUBLISHER,
        "world_id": normalized_world,
        "world_revision": _world_revision(normalized_world),
        "tier_revision": TIER_REVISION,
        "frozen_world_physics_sha256": expected_sha,
        "experiment_identity_homogeneous": not any_mixed_identities,
        "allow_mixed_cohorts": bool(allow_mixed_cohorts),
        "cohort_experiment_identities": cohort_identities,
        "allow_quarantined_cells": bool(allow_quarantined_cells),
        "quarantined_cells_present": bool(quarantined_cells),
        "quarantined_cells": quarantined_cells,
        "per_cell_reference_homogeneous": len(per_cell_reference_mismatches) == 0,
        "per_cell_reference_mismatches": per_cell_reference_mismatches,
        "eci_normalization": (
            "post_aggregation_clipped_0_1: min(1.0, max(0.0, seed_clustered_native_score) / 100.0) "
            "applied strictly to aggregated group means and bootstrap 95% CI bounds (never per-run); "
            "lossy external ingestion transform (native -100 to 100 scores remain primary); D_recipe and P are never pooled"
        ),
        "ci_method": "two_stage_seed_clustered_bootstrap_10000",
        "bootstrap_reps": DEFAULT_BOOTSTRAP_REPS,
        "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dirs": [
            Path(d).expanduser().name or "runs"
            for d in runs_dirs
        ],
        "summary": {
            "total_run_dirs_scanned": len(candidate_dirs),
            "completed_runs_included": len(records),
            "skipped_dirs_count": len(skipped_dirs),
            "groups_total": len(entries),
            "groups_by_seed_pool": {k: len(v) for k, v in by_seed_pool.items()},
        },
        "by_seed_pool": by_seed_pool,
        "entries": entries,
        "skipped_dirs": skipped_dirs,
    }


def _fmt_csv_val(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:.6f}"
    return str(val)


def entry_to_csv_row(entry: Mapping[str, Any]) -> dict[str, str]:
    """Flatten one aggregated ECI JSON entry into a CSV row dict matching ``CSV_COLUMNS``."""
    d_nat = entry["D_recipe"]["native"]
    d_eci = entry["D_recipe"]["eci"]
    p_nat = entry["P"]["native"]
    p_eci = entry["P"]["eci"]
    return {
        "benchmark": _fmt_csv_val(entry["benchmark"]),
        "world_id": _fmt_csv_val(entry["world_id"]),
        "world_revision": _fmt_csv_val(entry["world_revision"]),
        "tier": _fmt_csv_val(entry["tier"]),
        "seed_pool": _fmt_csv_val(entry["seed_pool"]),
        "model": _fmt_csv_val(entry["model"]),
        "alias": _fmt_csv_val(entry["alias"]),
        "provider_pin": _fmt_csv_val(entry["provider_pin"]),
        "reasoning_effort": _fmt_csv_val(entry["reasoning_effort"]),
        "n_runs": _fmt_csv_val(entry["n_runs"]),
        "n_seeds": _fmt_csv_val(entry["n_seeds"]),
        "seeds": ",".join(str(s) for s in entry["seeds"]),
        "n_voided_runs": _fmt_csv_val(entry["n_voided_runs"]),
        "d_recipe_native_mean": _fmt_csv_val(d_nat["mean"]),
        "d_recipe_native_se": _fmt_csv_val(d_nat["se"]),
        "d_recipe_native_ci95_low": _fmt_csv_val(d_nat["ci95"][0]),
        "d_recipe_native_ci95_high": _fmt_csv_val(d_nat["ci95"][1]),
        "d_recipe_eci_mean": _fmt_csv_val(d_eci["mean"]),
        "d_recipe_eci_se": _fmt_csv_val(d_eci["se"]),
        "d_recipe_eci_ci95_low": _fmt_csv_val(d_eci["ci95"][0]),
        "d_recipe_eci_ci95_high": _fmt_csv_val(d_eci["ci95"][1]),
        "p_native_mean": _fmt_csv_val(p_nat["mean"]),
        "p_native_se": _fmt_csv_val(p_nat["se"]),
        "p_native_ci95_low": _fmt_csv_val(p_nat["ci95"][0]),
        "p_native_ci95_high": _fmt_csv_val(p_nat["ci95"][1]),
        "p_eci_mean": _fmt_csv_val(p_eci["mean"]),
        "p_eci_se": _fmt_csv_val(p_eci["se"]),
        "p_eci_ci95_low": _fmt_csv_val(p_eci["ci95"][0]),
        "p_eci_ci95_high": _fmt_csv_val(p_eci["ci95"][1]),
        "d_net_mean": _fmt_csv_val(entry["d_net_mean"]),
        "outer_p_norm_mean": _fmt_csv_val(entry["outer_p_norm_mean"]),
        "textbook_p_norm_mean": _fmt_csv_val(entry["textbook_p_norm_mean"]),
        "batch_rejection_prob_mean": _fmt_csv_val(entry["batch_rejection_prob_mean"]),
        "api_cost_usd_mean": _fmt_csv_val(entry["api_cost_usd_mean"]),
        "api_cost_usd_arithmetic_mean": _fmt_csv_val(entry["api_cost_usd_arithmetic_mean"]),
        "api_cost_usd_total": _fmt_csv_val(entry["api_cost_usd_total"]),
        "containment_all_passed": _fmt_csv_val(entry["containment_all_passed"]),
        "audit_all_passed": _fmt_csv_val(entry["audit_all_passed"]),
        "safety_filter_triggered": _fmt_csv_val(entry["safety_filter_triggered"]),
        "safety_filter_refusal_count": _fmt_csv_val(entry["safety_filter_refusal_count"]),
        "safety_filter_refusal_rate": _fmt_csv_val(entry["safety_filter_refusal_rate"]),
        "clean_git": _fmt_csv_val(entry["clean_git"]),
        "is_free_route": _fmt_csv_val(entry["is_free_route"]),
        "is_provider_pinned": _fmt_csv_val(entry["is_provider_pinned"]),
        "official_eligible": _fmt_csv_val(entry["official_eligible"]),
        "status": _fmt_csv_val(entry["status"]),
        "ineligibility_reasons": ";".join(entry["ineligibility_reasons"]),
        "world_physics_sha256": _fmt_csv_val(entry["world_physics_sha256"]),
        "tier_revision": _fmt_csv_val(entry["tier_revision"]),
    }


def write_epoch_eci_outputs(
    payload: Mapping[str, Any],
    *,
    out_json: Path | str | None = None,
    out_csv: Path | str | None = None,
) -> tuple[Path | None, Path | None]:
    """Write Epoch ECI JSON and/or CSV artifacts to disk."""
    json_path: Path | None = None
    csv_path: Path | None = None

    if out_json is not None:
        json_path = Path(out_json).expanduser().resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if out_csv is not None:
        csv_path = Path(out_csv).expanduser().resolve()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
            writer.writeheader()
            for entry in payload["entries"]:
                writer.writerow(entry_to_csv_row(entry))

    return json_path, csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_epoch_eci",
        description=(
            "Export completed LDB v1 · Bioreactor run directories to unpooled "
            "Epoch AI ECI-ready JSON and CSV (-100 to 100 native + 0–1 clipped ECI)."
        ),
    )
    parser.add_argument(
        "--runs-dir",
        action="append",
        dest="runs_dirs",
        default=None,
        help=f"Run directory or parent runs directory (repeatable; default: {DEFAULT_RUNS_DIR})",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Destination path for Epoch ECI JSON export.",
    )
    parser.add_argument(
        "--out-csv",
        default=None,
        help="Destination path for Epoch ECI CSV export.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory to write both ldb_v1_epoch_eci.json and ldb_v1_epoch_eci.csv.",
    )
    parser.add_argument(
        "--world",
        default=WORLD_ID,
        help=f"World ID to export (default: {WORLD_ID}; pass 'all' to include all worlds).",
    )
    parser.add_argument(
        "--tiers",
        default=None,
        help="Comma-separated tier allowlist (default: L1,L2,L3 for bioreactor; L1,L2,L3,L4,L5 for other worlds).",
    )
    parser.add_argument(
        "--include-dev",
        action="store_true",
        help="Include DEV seed-pool runs (always marked official_eligible=false).",
    )
    parser.add_argument(
        "--allow-mixed-cohorts",
        action="store_true",
        help="Allow mixing distinct experiment_identity configurations within a cohort (default: refuse).",
    )
    parser.add_argument(
        "--allow-quarantined-cells",
        action="store_true",
        help="Allow diagnostic export when a (world_id, tier, seed) cell is quarantined (default: refuse).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    runs_dirs = args.runs_dirs if args.runs_dirs else [str(DEFAULT_RUNS_DIR)]
    tiers = (
        [tok.strip().upper() for tok in str(args.tiers).split(",") if tok.strip()]
        if args.tiers
        else None
    )
    pools = list(DEFAULT_POOLS)
    if args.include_dev:
        pools.append("dev")

    try:
        payload = build_epoch_eci_export(
            runs_dirs,
            world_id=args.world,
            tiers=tiers,
            pools=pools,
            allow_mixed_cohorts=args.allow_mixed_cohorts,
            allow_quarantined_cells=args.allow_quarantined_cells,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out_json = args.out_json
    out_csv = args.out_csv
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_json = out_json or str(out_dir / "ldb_v1_epoch_eci.json")
        out_csv = out_csv or str(out_dir / "ldb_v1_epoch_eci.csv")

    if out_json or out_csv:
        json_path, csv_path = write_epoch_eci_outputs(payload, out_json=out_json, out_csv=out_csv)
        print(
            json.dumps(
                {
                    "summary": payload["summary"],
                    "out_json": str(json_path) if json_path else None,
                    "out_csv": str(csv_path) if csv_path else None,
                },
                indent=2,
            )
        )
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
