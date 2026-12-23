#!/usr/bin/env python3
"""Invariant 27 statistical reporting for Latent Dynamics Bench (LDB v1).

Computes seed-clustered bootstrap 95% confidence intervals, same-seed paired
model-difference bootstrap 95% CIs, two-way linear mixed-effects / pooled-residual
Student-t inference (`score ~ model + (1 | seed)`) with Holm-Bonferroni step-down
adjusted p-values, and cross-seed reliability metrics (ICC with exact/Satterthwaite
analytical 95% CIs and seed-split Spearman rank correlation) for:
  - D_recipe
  - P
  - outer_p_norm
  - batch_rejection_prob
  - api_cost_usd

Enforces Invariant 27 ("Three seeds before any claim"): any cohort or model with
fewer than 3 distinct seeds is explicitly tagged ``pilot_only`` in both JSON and
Markdown outputs, and voided/containment-failed runs are excluded by default
(Invariants 24-25) and itemized in an audit section.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import f as f_dist, spearmanr, t as t_dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workcell.refusal import (
    REFUSAL_TYPE_IN_WEIGHTS_TURN0,
    REFUSAL_TYPE_NONE,
    REFUSAL_TYPE_PROVIDER_SAFETY_FILTER,
    classify_run_refusal,
)
from workcell.snapshot import evaluate_run_eligibility

METRICS: tuple[str, ...] = (
    "D_recipe",
    "P",
    "outer_p_norm",
    "batch_rejection_prob",
    "api_cost_usd",
)

METRIC_LABELS: dict[str, str] = {
    "D_recipe": "D_recipe (-100 to 100)",
    "P": "P (-100 to 100)",
    "outer_p_norm": "outer_p_norm (-100 to 100)",
    "batch_rejection_prob": "batch_rejection_prob",
    "api_cost_usd": "api_cost_usd ($)",
}

MIN_OFFICIAL_SEEDS: int = 3
PRIMARY_PAIRWISE_METRICS: tuple[str, ...] = ("D_recipe", "P", "outer_p_norm")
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
    run_dir: str
    world_id: str
    alias: str
    model: str
    tier: str
    seed: int
    seed_pool: str
    tier_revision: str
    world_physics_sha256: str
    experiment_identity: ExperimentIdentity
    containment_passed: bool | None
    scores_voided: bool
    d_quoted: bool | None
    d_omission_reason: str | None
    p_omission_reason: str | None
    containment_breaches_count: int
    canary_hits_count: int
    leak_audit_hits_count: int
    benchmark_name_hits_count: int
    metrics: dict[str, float | None]
    cell_quarantine_required: bool = False
    v_star_monotone_updated: bool = False
    v_star_dollars: float | None = None
    v_standard_dollars: float | None = None
    approved_gold_cert_sha256: str | None = None
    decision_eval_k: int | None = None
    refusal_detected: bool = False
    in_weights_refusal_detected: bool = False
    provider_safety_filter_detected: bool = False
    refusal_type: str = REFUSAL_TYPE_NONE
    refusal_evidence: tuple[str, ...] = ()
    audit_passed: bool = False
    infrastructure_incident: bool = False
    historical_replay: bool = False
    eligibility_scorable: bool = True
    eligibility_reasons: tuple[str, ...] = ()


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _opt_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _opt_bool(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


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

    world_id = str(_first_present(sources, "world_id") or "bioreactor").strip().lower()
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
    """Verify all runs in ``records`` share a single canonical ``ExperimentIdentity`` unless explicitly allowed."""
    grouped_runs: dict[ExperimentIdentity, list[str]] = defaultdict(list)
    for rec in records:
        grouped_runs[rec.experiment_identity].append(rec.run_dir)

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
                "flagged_runs": sorted({r.run_dir for r in flagged_runs}),
                "affected_models": sorted({r.alias or r.model for r in cell_runs}),
                "affected_runs": sorted({r.run_dir for r in cell_runs}),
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
                "affected_runs": sorted({r.run_dir for r in cell_runs}),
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


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_run_records(
    runs_dir: Path,
    *,
    world_id: str | None = None,
    tier: str | None = None,
    seed_pool: str = "all",
    tier_revision: str = "LDB-v2.0",
    world_physics_sha256: str | None = None,
) -> tuple[list[RunRecord], list[RunRecord]]:
    """Load run directories matching filters, returning ``(included, excluded_voided)``."""
    target_world = (
        world_id.strip().lower()
        if world_id and world_id.strip().lower() != "all"
        else None
    )
    target_tier = tier.strip().upper() if tier else None
    target_pool = seed_pool.strip().lower() if seed_pool else "all"
    target_rev = tier_revision.strip() if tier_revision else "all"
    target_sha = world_physics_sha256.strip().lower() if world_physics_sha256 else None

    included: list[RunRecord] = []
    excluded_voided: list[RunRecord] = []

    if not runs_dir.is_dir():
        raise FileNotFoundError(f"runs directory not found: {runs_dir}")

    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        rs = _read_json(child / "run_summary.json")
        if not rs:
            continue
        rm = _read_json(child / "run_manifest.json")
        de = _read_json(child / "decision_eval.json")
        if not de and isinstance(rs.get("decision_eval"), Mapping):
            de = dict(rs["decision_eval"])
        ps = _read_json(child / "prediction_score.json")
        if not ps and isinstance(rs.get("prediction_score"), Mapping):
            ps = dict(rs["prediction_score"])
        cr = _read_json(child / "containment_report.json")
        if not cr and isinstance(rs.get("containment"), Mapping):
            cr = dict(rs["containment"])

        rec_world = str(rs.get("world_id") or de.get("world_id") or "bioreactor").strip().lower()
        rec_tier = str(rs.get("tier") or de.get("tier_id") or "").strip().upper()
        rec_pool = str(rs.get("seed_pool") or de.get("seed_pool") or "").strip().lower()
        rec_rev = str(rs.get("tier_revision") or de.get("tier_revision") or "").strip()
        rec_sha = str(rs.get("world_physics_sha256") or de.get("world_physics_sha256") or "").strip().lower()
        raw_seed = rs.get("seed")
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            continue

        refusal_info = classify_run_refusal(rs, run_dir=child, decision_eval=de)
        refusal_detected = bool(refusal_info["refusal_detected"])
        in_weights_refusal_detected = bool(refusal_info["in_weights_refusal_detected"])
        provider_safety_filter_detected = bool(refusal_info["provider_safety_filter_detected"])
        refusal_type = str(refusal_info["refusal_type"])
        refusal_evidence = tuple(str(x) for x in refusal_info["refusal_evidence"])

        eligibility = evaluate_run_eligibility(
            child,
            summary=rs,
            manifest=rm if rm else None,
            refusal_detected=refusal_detected,
            safety_filter_triggered=provider_safety_filter_detected,
            require_standalone_artifacts=False,
        )
        if eligibility.historical_replay:
            rec_pool = "historical_replay"

        if target_world and rec_world != target_world:
            continue
        if target_tier and rec_tier != target_tier:
            continue
        if target_pool != "all" and rec_pool != target_pool:
            continue
        if target_rev.lower() != "all" and rec_rev != target_rev:
            continue
        if target_sha and not rec_sha.startswith(target_sha):
            continue

        alias = str(rs.get("alias") or rs.get("model") or child.name).strip()
        model = str(rs.get("model") or alias).strip()

        containment_passed: bool | None = eligibility.containment_passed
        scores_voided = eligibility.scores_voided

        d_quoted_raw = de.get("d_quoted")
        d_quoted = bool(d_quoted_raw) if d_quoted_raw is not None else None

        d_val = _finite_float(de.get("d_recipe_score"))
        if d_quoted is False:
            d_val = None
        p_val = _finite_float(ps.get("p_score"))
        outer_p_val = _finite_float(ps.get("outer_p_norm"))
        rej_val = _finite_float(de.get("batch_rejection_prob"))

        api_cost = _finite_float(rs.get("total_api_cost_usd_client"))
        if api_cost is None:
            reconciled = rs.get("reconciled_ledger_spend")
            if isinstance(reconciled, Mapping):
                api_cost = _finite_float(reconciled.get("run_ledger_settled_usd"))

        cell_quarantine_required, v_star_monotone_updated = extract_quarantine_flags(rs, de)
        v_star_dollars, v_standard_dollars, approved_gold_cert_sha256, decision_eval_k = (
            extract_reference_identity(rs, de, rm)
        )
        metric_scorable = eligibility.scorable

        rec = RunRecord(
            run_dir=child.name,
            world_id=rec_world,
            alias=alias,
            model=model,
            tier=rec_tier,
            seed=int(raw_seed),
            seed_pool=rec_pool,
            tier_revision=rec_rev,
            world_physics_sha256=rec_sha,
            experiment_identity=extract_experiment_identity(rs, rm),
            containment_passed=containment_passed,
            scores_voided=scores_voided,
            d_quoted=d_quoted,
            d_omission_reason=(
                str(de["d_omission_reason"]) if de.get("d_omission_reason") is not None else None
            ),
            p_omission_reason=(
                str(ps["p_omission_reason"]) if ps.get("p_omission_reason") is not None else None
            ),
            containment_breaches_count=len(cr.get("containment_breaches") or ()),
            canary_hits_count=len(cr.get("canary_hits") or ()),
            leak_audit_hits_count=len(cr.get("leak_audit_hits") or ()),
            benchmark_name_hits_count=len(cr.get("benchmark_name_hits") or ()),
            metrics={
                "D_recipe": d_val if metric_scorable else None,
                "P": p_val if metric_scorable else None,
                "outer_p_norm": outer_p_val if metric_scorable else None,
                "batch_rejection_prob": rej_val if metric_scorable else None,
                "api_cost_usd": api_cost,
            },
            cell_quarantine_required=cell_quarantine_required,
            v_star_monotone_updated=v_star_monotone_updated,
            v_star_dollars=v_star_dollars,
            v_standard_dollars=v_standard_dollars,
            approved_gold_cert_sha256=approved_gold_cert_sha256,
            decision_eval_k=decision_eval_k,
            refusal_detected=refusal_detected,
            in_weights_refusal_detected=in_weights_refusal_detected,
            provider_safety_filter_detected=provider_safety_filter_detected,
            refusal_type=refusal_type,
            refusal_evidence=refusal_evidence,
            audit_passed=eligibility.audit_passed,
            infrastructure_incident=eligibility.infrastructure_incident,
            historical_replay=eligibility.historical_replay,
            eligibility_scorable=eligibility.scorable,
            eligibility_reasons=eligibility.reasons,
        )
        if not eligibility.scorable:
            excluded_voided.append(rec)
        else:
            included.append(rec)

    return included, excluded_voided


def _two_stage_cluster_bootstrap(
    seed_clusters: Sequence[np.ndarray],
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Two-stage seed-clustered bootstrap returning ``(n_reps,)`` resampled means."""
    n_seeds = len(seed_clusters)
    if n_seeds == 0:
        return np.empty(0, dtype=float)

    # Pre-draw cluster-level resampling indices: shape (n_reps, n_seeds)
    cluster_idx = rng.integers(0, n_seeds, size=(n_reps, n_seeds))

    # Fast path when every seed has a single replicate
    if all(len(c) == 1 for c in seed_clusters):
        means = np.array([float(c[0]) for c in seed_clusters], dtype=float)
        return means[cluster_idx].mean(axis=1)

    # Two-stage path: resample replicates with replacement inside each multi-rep cluster
    # For each drawn (b, k), sample a replicate-bootstrap mean for that seed.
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


def summarize_metric_clustered(
    seed_to_vals: Mapping[int, Sequence[float]],
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute equal-seed-weight mean and seed-clustered bootstrap 95% CI."""
    valid_seeds = sorted(s for s, vals in seed_to_vals.items() if vals)
    n_seeds = len(valid_seeds)
    n_runs = sum(len(seed_to_vals[s]) for s in valid_seeds)
    pilot_only = n_seeds < MIN_OFFICIAL_SEEDS

    if n_seeds == 0:
        return {
            "n_seeds": 0,
            "n_runs": 0,
            "pilot_only": True,
            "cohort_status": "no_data",
            "ci_status": "no_data",
            "point_estimate": None,
            "raw_run_mean": None,
            "seed_sd": None,
            "bootstrap_se": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "per_seed_means": {},
        }

    clusters = [np.asarray(seed_to_vals[s], dtype=float) for s in valid_seeds]
    seed_means = np.array([float(c.mean()) for c in clusters], dtype=float)
    all_runs = np.concatenate(clusters)
    point_est = float(seed_means.mean())
    raw_mean = float(all_runs.mean())
    seed_sd = float(seed_means.std(ddof=1)) if n_seeds >= 2 else None
    per_seed = {str(s): round(float(c.mean()), 6) for s, c in zip(valid_seeds, clusters)}

    if n_seeds == 1:
        arr = clusters[0]
        if len(arr) == 1:
            return {
                "n_seeds": 1,
                "n_runs": 1,
                "pilot_only": True,
                "cohort_status": "pilot_only",
                "ci_status": "insufficient_seeds_single_run",
                "point_estimate": round(point_est, 6),
                "raw_run_mean": round(raw_mean, 6),
                "seed_sd": None,
                "bootstrap_se": None,
                "ci_95_low": None,
                "ci_95_high": None,
                "per_seed_means": per_seed,
            }
        # Within-seed replicate bootstrap only (cannot measure cross-seed variance)
        sub = rng.integers(0, len(arr), size=(n_reps, len(arr)))
        boot = arr[sub].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {
            "n_seeds": 1,
            "n_runs": n_runs,
            "pilot_only": True,
            "cohort_status": "pilot_only",
            "ci_status": "single_seed_replicates_only",
            "point_estimate": round(point_est, 6),
            "raw_run_mean": round(raw_mean, 6),
            "seed_sd": None,
            "bootstrap_se": round(float(boot.std(ddof=1)), 6),
            "ci_95_low": round(float(lo), 6),
            "ci_95_high": round(float(hi), 6),
            "per_seed_means": per_seed,
        }

    boot = _two_stage_cluster_bootstrap(clusters, n_reps=n_reps, rng=rng)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_seeds": n_seeds,
        "n_runs": n_runs,
        "pilot_only": pilot_only,
        "cohort_status": "pilot_only" if pilot_only else "official_eligible",
        "ci_status": "pilot_2seed_discrete" if n_seeds == 2 else "clustered_bootstrap_95ci",
        "point_estimate": round(point_est, 6),
        "raw_run_mean": round(raw_mean, 6),
        "seed_sd": round(seed_sd, 6) if seed_sd is not None else None,
        "bootstrap_se": round(float(boot.std(ddof=1)), 6),
        "ci_95_low": round(float(lo), 6),
        "ci_95_high": round(float(hi), 6),
        "per_seed_means": per_seed,
    }


def paired_difference_bootstrap(
    a_seeds: Mapping[int, Sequence[float]],
    b_seeds: Mapping[int, Sequence[float]],
    *,
    n_reps: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Same-seed paired two-stage cluster bootstrap for ``model_a - model_b``."""
    shared = sorted(s for s in set(a_seeds) & set(b_seeds) if a_seeds[s] and b_seeds[s])
    n_shared = len(shared)
    if n_shared == 0:
        return None

    a_clusters = [np.asarray(a_seeds[s], dtype=float) for s in shared]
    b_clusters = [np.asarray(b_seeds[s], dtype=float) for s in shared]
    diffs_by_seed = {
        str(s): round(float(ac.mean() - bc.mean()), 6)
        for s, ac, bc in zip(shared, a_clusters, b_clusters)
    }
    point_diff = float(np.mean([ac.mean() - bc.mean() for ac, bc in zip(a_clusters, b_clusters)]))
    pilot_only = n_shared < MIN_OFFICIAL_SEEDS

    if n_shared == 1:
        a_arr, b_arr = a_clusters[0], b_clusters[0]
        if len(a_arr) == 1 and len(b_arr) == 1:
            return {
                "n_shared_seeds": 1,
                "shared_seeds": shared,
                "pilot_only": True,
                "ci_status": "insufficient_shared_seeds",
                "mean_diff": round(point_diff, 6),
                "bootstrap_se": None,
                "ci_95_low": None,
                "ci_95_high": None,
                "p_a_gt_b": None,
                "ci_excludes_zero": False,
                "claimable_separation": False,
                "per_seed_diffs": diffs_by_seed,
            }
        a_sub = a_arr[rng.integers(0, len(a_arr), size=(n_reps, len(a_arr)))].mean(axis=1)
        b_sub = b_arr[rng.integers(0, len(b_arr), size=(n_reps, len(b_arr)))].mean(axis=1)
        boot = a_sub - b_sub
        lo, hi = np.percentile(boot, [2.5, 97.5])
        excl = bool(lo > 0.0 or hi < 0.0)
        return {
            "n_shared_seeds": 1,
            "shared_seeds": shared,
            "pilot_only": True,
            "ci_status": "single_seed_replicates_only",
            "mean_diff": round(point_diff, 6),
            "bootstrap_se": round(float(boot.std(ddof=1)), 6),
            "ci_95_low": round(float(lo), 6),
            "ci_95_high": round(float(hi), 6),
            "p_a_gt_b": round(float(np.mean(boot > 0.0)), 6),
            "ci_excludes_zero": excl,
            "claimable_separation": False,
            "per_seed_diffs": diffs_by_seed,
        }

    # Draw shared seed indices with replacement: (n_reps, n_shared)
    cluster_idx = rng.integers(0, n_shared, size=(n_reps, n_shared))
    boot_diffs = np.empty((n_reps, n_shared), dtype=float)
    for s_idx, (a_arr, b_arr) in enumerate(zip(a_clusters, b_clusters)):
        mask = cluster_idx == s_idx
        count = int(np.sum(mask))
        if count == 0:
            continue
        if len(a_arr) == 1:
            a_draw = np.full(count, float(a_arr[0]), dtype=float)
        else:
            a_draw = a_arr[rng.integers(0, len(a_arr), size=(count, len(a_arr)))].mean(axis=1)
        if len(b_arr) == 1:
            b_draw = np.full(count, float(b_arr[0]), dtype=float)
        else:
            b_draw = b_arr[rng.integers(0, len(b_arr), size=(count, len(b_arr)))].mean(axis=1)
        boot_diffs[mask] = a_draw - b_draw

    boot = boot_diffs.mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    excl = bool(lo > 0.0 or hi < 0.0)
    return {
        "n_shared_seeds": n_shared,
        "shared_seeds": shared,
        "pilot_only": pilot_only,
        "ci_status": "pilot_2seed_discrete" if n_shared == 2 else "paired_clustered_bootstrap_95ci",
        "mean_diff": round(point_diff, 6),
        "bootstrap_se": round(float(boot.std(ddof=1)), 6),
        "ci_95_low": round(float(lo), 6),
        "ci_95_high": round(float(hi), 6),
        "p_a_gt_b": round(float(np.mean(boot > 0.0)), 6),
        "ci_excludes_zero": excl,
        "claimable_separation": (not pilot_only) and excl,
        "per_seed_diffs": diffs_by_seed,
    }


def _format_ci_pair(lo: float | None, hi: float | None) -> list[float] | None:
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return [round(float(lo), 6), round(float(hi), 6)]


def _compute_two_way_icc(
    matrix: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute Shrout & Fleiss (1979) / McGraw & Wong (1996) two-way ICCs and 95% CIs.

    ``matrix`` has shape ``(n_models, k_seeds)`` with finite seed-level means.
    - ``ICC(3,1)`` & ``ICC(3,k)`` 95% CIs use exact F-distribution pivots.
    - ``ICC(2,1)`` & ``ICC(2,k)`` 95% CIs use the Satterthwaite F-approximation
      (McGraw & Wong 1996, Table 7; Shrout & Fleiss 1979).
    """
    n, k = matrix.shape
    if n < 2 or k < 2:
        return {
            "icc_2_1": None,
            "icc_2_1_ci_95": None,
            "icc_2_k": None,
            "icc_2_k_ci_95": None,
            "icc_3_1": None,
            "icc_3_1_ci_95": None,
            "icc_3_k": None,
            "icc_3_k_ci_95": None,
        }

    grand_mean = float(matrix.mean())
    row_means = matrix.mean(axis=1, keepdims=True)
    col_means = matrix.mean(axis=0, keepdims=True)

    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    resid = matrix - row_means - col_means + grand_mean
    ss_err = float(np.sum(resid ** 2))

    df1 = n - 1
    df2 = (n - 1) * (k - 1)
    ms_r = ss_rows / df1
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / df2

    def _safe_div_raw(num: float, den: float) -> float | None:
        if abs(den) < 1e-15:
            return None
        val = num / den
        return float(val) if math.isfinite(val) else None

    def _round_opt(val: float | None) -> float | None:
        return None if val is None else round(val, 6)

    raw_2_1 = _safe_div_raw(ms_r - ms_e, ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e))
    raw_2_k = _safe_div_raw(ms_r - ms_e, ms_r + (ms_c - ms_e) / n)
    raw_3_1 = _safe_div_raw(ms_r - ms_e, ms_r + (k - 1) * ms_e)
    raw_3_k = _safe_div_raw(ms_r - ms_e, ms_r)

    q = 1.0 - alpha / 2.0

    # Exact F-distribution 95% CIs for ICC(3,1) and ICC(3,k)
    ci_3_1: list[float] | None = None
    ci_3_k: list[float] | None = None
    if ms_e <= 1e-15:
        if ms_r > 1e-15:
            ci_3_1 = [1.0, 1.0]
            ci_3_k = [1.0, 1.0]
    else:
        f_obs = ms_r / ms_e
        f_lo_crit = float(f_dist.ppf(q, df1, df2))
        f_hi_crit = float(f_dist.ppf(q, df2, df1))
        fl = f_obs / f_lo_crit
        fu = f_obs * f_hi_crit
        ci_3_1 = _format_ci_pair((fl - 1.0) / (fl + k - 1.0), (fu - 1.0) / (fu + k - 1.0))
        if raw_3_k is not None and fl > 1e-15 and fu > 1e-15:
            ci_3_k = _format_ci_pair(1.0 - 1.0 / fl, 1.0 - 1.0 / fu)

    # Satterthwaite F-approximation 95% CIs for ICC(2,1) and ICC(2,k)
    # (McGraw & Wong 1996, Table 7; Shrout & Fleiss 1979)
    ci_2_1: list[float] | None = None
    ci_2_k: list[float] | None = None
    if ms_e <= 1e-15 and ms_c <= 1e-15:
        if ms_r > 1e-15:
            ci_2_1 = [1.0, 1.0]
            ci_2_k = [1.0, 1.0]
    elif raw_2_1 is not None and ms_r > 1e-15:
        # Scale-invariant form of Satterthwaite weights (avoids 1/(1-r) blowup as r -> 1)
        a_tilde = (k * raw_2_1) / n
        b_tilde = (1.0 - raw_2_1) + (k * raw_2_1 * (n - 1)) / n
        v_num = (a_tilde * ms_c + b_tilde * ms_e) ** 2
        v_den = ((a_tilde * ms_c) ** 2) / (k - 1) + ((b_tilde * ms_e) ** 2) / df2
        if v_num > 1e-15 and v_den > 1e-15:
            v = v_num / v_den
            f_star_lo = float(f_dist.ppf(q, df1, v))
            f_star_hi = float(f_dist.ppf(q, v, df1))

            d21_l = f_star_lo * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r
            d21_u = k * ms_c + (k * n - k - n) * ms_e + n * f_star_hi * ms_r
            if d21_l > 1e-15 and d21_u > 1e-15:
                l_2_1 = n * (ms_r - f_star_lo * ms_e) / d21_l
                u_2_1 = n * (f_star_hi * ms_r - ms_e) / d21_u
                ci_2_1 = _format_ci_pair(l_2_1, u_2_1)

            d2k_l = f_star_lo * (ms_c - ms_e) + n * ms_r
            d2k_u = (ms_c - ms_e) + n * f_star_hi * ms_r
            if d2k_l > 1e-15 and d2k_u > 1e-15:
                l_2_k = n * (ms_r - f_star_lo * ms_e) / d2k_l
                u_2_k = n * (f_star_hi * ms_r - ms_e) / d2k_u
                ci_2_k = _format_ci_pair(l_2_k, u_2_k)

    return {
        "icc_2_1": _round_opt(raw_2_1),
        "icc_2_1_ci_95": ci_2_1,
        "icc_2_k": _round_opt(raw_2_k),
        "icc_2_k_ci_95": ci_2_k,
        "icc_3_1": _round_opt(raw_3_1),
        "icc_3_1_ci_95": ci_3_1,
        "icc_3_k": _round_opt(raw_3_k),
        "icc_3_k_ci_95": ci_3_k,
    }


def _compute_within_seed_replicate_icc1(
    groups: Sequence[Sequence[float]],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """One-way random-effects ICC(1,1) and exact F-distribution 95% CI across multi-replicate cells."""
    multi = [np.asarray(g, dtype=float) for g in groups if len(g) >= 2]
    if len(multi) < 2:
        return {"n_multi_rep_cells": len(multi), "icc_1_1": None, "icc_1_1_ci_95": None}

    k_groups = len(multi)
    ns = np.array([len(g) for g in multi], dtype=float)
    n_total = float(ns.sum())
    grand_mean = float(np.concatenate(multi).mean())

    ss_between = float(sum(len(g) * (float(g.mean()) - grand_mean) ** 2 for g in multi))
    ss_within = float(sum(float(np.sum((g - float(g.mean())) ** 2)) for g in multi))

    df_between = k_groups - 1
    df_within = n_total - k_groups
    if df_between <= 0 or df_within <= 0:
        return {"n_multi_rep_cells": len(multi), "icc_1_1": None, "icc_1_1_ci_95": None}

    ms_b = ss_between / df_between
    ms_w = ss_within / df_within
    # Effective group size k0 for unbalanced replicates (Fleiss & Shrout)
    k0 = (n_total - float(np.sum(ns ** 2)) / n_total) / (k_groups - 1)
    denom = ms_b + (k0 - 1.0) * ms_w
    icc1 = None if abs(denom) < 1e-15 else round(float((ms_b - ms_w) / denom), 6)

    ci_1_1: list[float] | None = None
    if icc1 is not None:
        if ms_w <= 1e-15:
            if ms_b > 1e-15:
                ci_1_1 = [1.0, 1.0]
        else:
            q = 1.0 - alpha / 2.0
            f_obs = ms_b / ms_w
            fl = f_obs / float(f_dist.ppf(q, df_between, df_within))
            fu = f_obs * float(f_dist.ppf(q, df_within, df_between))
            ci_1_1 = _format_ci_pair(
                (fl - 1.0) / (fl + k0 - 1.0),
                (fu - 1.0) / (fu + k0 - 1.0),
            )

    return {"n_multi_rep_cells": len(multi), "icc_1_1": icc1, "icc_1_1_ci_95": ci_1_1}


def holm_bonferroni_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1.0)."""
    adjusted: list[float | None] = [None] * len(p_values)
    valid: list[tuple[int, float]] = [
        (i, float(p))
        for i, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    m = len(valid)
    if m == 0:
        return adjusted

    valid.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(valid):
        p_clamped = min(1.0, max(0.0, p_val))
        step_adj = min(1.0, (m - rank) * p_clamped)
        if step_adj < running_max:
            step_adj = running_max
        else:
            running_max = step_adj
        adjusted[orig_idx] = float(step_adj)
    return adjusted


def fit_two_way_pooled_residual(
    model_seed_vals: Mapping[str, Mapping[int, Sequence[float]]],
) -> dict[str, Any]:
    """Fit two-way linear mixed-effects / pooled-residual model ``score ~ model + (1 | seed)``.

    Replicates within any ``(model, seed)`` cell are averaged first so each seed remains
    the independent cluster unit. On balanced ``M x S`` matrices this yields the exact
    two-way ANOVA / REML residual variance ``s_e^2 = SS_err / ((M - 1)(S - 1))``; on
    unbalanced cell-mean matrices it fits the exact two-way additive OLS residual variance
    ``s_e^2 = SS_err / (N_cells - rank(X))``.
    """
    cell_means: dict[tuple[str, int], float] = {}
    for model_name, smap in model_seed_vals.items():
        for seed, vals in smap.items():
            if vals:
                cell_means[(model_name, int(seed))] = float(np.mean(vals))

    models = sorted({m for m, _ in cell_means})
    seeds = sorted({s for _, s in cell_means})
    n_models = len(models)
    n_seeds = len(seeds)
    n_cells = len(cell_means)
    balanced = n_models >= 2 and n_seeds >= 2 and n_cells == n_models * n_seeds

    if n_models < 2 or n_seeds < 2:
        return {
            "n_models": n_models,
            "n_seeds": n_seeds,
            "n_cells": n_cells,
            "balanced": False,
            "df_model": max(0, n_models - 1),
            "df_seed": max(0, n_seeds - 1),
            "df_err": 0,
            "ss_err": None,
            "ms_err": None,
            "residual_sd": None,
            "ms_model": None,
            "ms_seed": None,
            "f_model": None,
            "p_model_omnibus": None,
            "seed_var_component": None,
        }

    if balanced:
        mat = np.array(
            [[cell_means[(m, s)] for s in seeds] for m in models],
            dtype=float,
        )
        grand_mean = float(mat.mean())
        row_means = mat.mean(axis=1, keepdims=True)
        col_means = mat.mean(axis=0, keepdims=True)
        ss_model = float(n_seeds * np.sum((row_means - grand_mean) ** 2))
        ss_seed = float(n_models * np.sum((col_means - grand_mean) ** 2))
        resid = mat - row_means - col_means + grand_mean
        ss_err = float(np.sum(resid ** 2))

        df_model = n_models - 1
        df_seed = n_seeds - 1
        df_err = df_model * df_seed
        ms_model = ss_model / df_model
        ms_seed = ss_seed / df_seed
        ms_err = ss_err / df_err
        residual_sd = math.sqrt(max(0.0, ms_err))
        if ms_err > 1e-15:
            f_model: float | None = ms_model / ms_err
            p_omnibus: float | None = float(f_dist.sf(f_model, df_model, df_err))
        else:
            f_model = None
            p_omnibus = 0.0 if ms_model > 1e-15 else 1.0
        seed_var = max(0.0, (ms_seed - ms_err) / n_models)
        return {
            "n_models": n_models,
            "n_seeds": n_seeds,
            "n_cells": n_cells,
            "balanced": True,
            "df_model": df_model,
            "df_seed": df_seed,
            "df_err": df_err,
            "ss_err": round(ss_err, 6),
            "ms_err": round(ms_err, 6),
            "_ms_err_raw": ms_err,
            "residual_sd": round(residual_sd, 6),
            "ms_model": round(ms_model, 6),
            "ms_seed": round(ms_seed, 6),
            "f_model": round(f_model, 6) if f_model is not None else None,
            "p_model_omnibus": p_omnibus,
            "seed_var_component": round(seed_var, 6),
        }

    # Unbalanced two-way additive OLS on cell means: y ~ 1 + model + seed
    model_idx = {m: i for i, m in enumerate(models)}
    seed_idx = {s: i for i, s in enumerate(seeds)}
    keys = sorted(cell_means.keys())
    y = np.array([cell_means[k] for k in keys], dtype=float)

    n_cols_full = 1 + (n_models - 1) + (n_seeds - 1)
    x_full = np.zeros((n_cells, n_cols_full), dtype=float)
    x_seed = np.zeros((n_cells, 1 + (n_seeds - 1)), dtype=float)
    x_full[:, 0] = 1.0
    x_seed[:, 0] = 1.0
    for row_i, (m, s) in enumerate(keys):
        mi = model_idx[m]
        si = seed_idx[s]
        if mi > 0:
            x_full[row_i, mi] = 1.0
        if si > 0:
            x_full[row_i, (n_models - 1) + si] = 1.0
            x_seed[row_i, si] = 1.0

    beta_full, _, rank_full, _ = np.linalg.lstsq(x_full, y, rcond=None)
    resid_full = y - x_full @ beta_full
    ss_err = float(np.sum(resid_full ** 2))
    df_err = int(n_cells - rank_full)

    beta_seed, _, rank_seed, _ = np.linalg.lstsq(x_seed, y, rcond=None)
    resid_seed = y - x_seed @ beta_seed
    ss_seed_only = float(np.sum(resid_seed ** 2))
    df_model_eff = int(rank_full - rank_seed)
    ss_model_adj = max(0.0, ss_seed_only - ss_err)

    if df_err < 1:
        return {
            "n_models": n_models,
            "n_seeds": n_seeds,
            "n_cells": n_cells,
            "balanced": False,
            "df_model": df_model_eff,
            "df_seed": int(rank_seed - 1),
            "df_err": 0,
            "ss_err": round(ss_err, 6),
            "ms_err": None,
            "residual_sd": None,
            "ms_model": None,
            "ms_seed": None,
            "f_model": None,
            "p_model_omnibus": None,
            "seed_var_component": None,
        }

    ms_err = ss_err / df_err
    residual_sd = math.sqrt(max(0.0, ms_err))
    ms_model_opt: float | None = ss_model_adj / df_model_eff if df_model_eff >= 1 else None
    if ms_model_opt is not None and ms_err > 1e-15:
        f_model_u: float | None = ms_model_opt / ms_err
        p_omnibus_u: float | None = float(f_dist.sf(f_model_u, df_model_eff, df_err))
    elif ms_model_opt is not None:
        f_model_u = None
        p_omnibus_u = 0.0 if ms_model_opt > 1e-15 else 1.0
    else:
        f_model_u = None
        p_omnibus_u = None

    return {
        "n_models": n_models,
        "n_seeds": n_seeds,
        "n_cells": n_cells,
        "balanced": False,
        "df_model": df_model_eff,
        "df_seed": int(rank_seed - 1),
        "df_err": df_err,
        "ss_err": round(ss_err, 6),
        "ms_err": round(ms_err, 6),
        "_ms_err_raw": ms_err,
        "residual_sd": round(residual_sd, 6),
        "ms_model": round(ms_model_opt, 6) if ms_model_opt is not None else None,
        "ms_seed": None,
        "f_model": round(f_model_u, 6) if f_model_u is not None else None,
        "p_model_omnibus": p_omnibus_u,
        "seed_var_component": None,
    }


def attach_pooled_residual_inference(
    pairs: list[dict[str, Any]],
    model_seed_vals: Mapping[str, Mapping[int, Sequence[float]]],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Attach pooled-residual Student-t 95% CIs and Holm-Bonferroni p-values to pair dicts.

    Mutates each dict in ``pairs`` in place (preserving all existing bootstrap fields) and
    returns the public mixed-model summary dict for this metric.
    """
    fit = fit_two_way_pooled_residual(model_seed_vals)
    ms_err_raw = fit.pop("_ms_err_raw", None)
    df_err = int(fit["df_err"])

    raw_p_values: list[float | None] = []
    paired_t_raw_p_values: list[float | None] = []
    t_crit = float(t_dist.ppf(1.0 - alpha / 2.0, df_err)) if df_err >= 1 else None

    for item in pairs:
        a = item["model_a"]
        b = item["model_b"]
        shared = item.get("shared_seeds") or []
        n_shared = len(shared)

        a_smap = model_seed_vals.get(a, {})
        b_smap = model_seed_vals.get(b, {})
        diffs_arr = (
            np.array(
                [float(np.mean(a_smap[s])) - float(np.mean(b_smap[s])) for s in shared],
                dtype=float,
            )
            if n_shared >= 1
            else np.array([], dtype=float)
        )

        # Heteroscedastic sensitivity: pair-specific paired Student-t (df = n_shared - 1)
        if n_shared >= 2:
            pt_df = n_shared - 1
            pt_mean = float(diffs_arr.mean())
            pt_sd = float(diffs_arr.std(ddof=1))
            pt_se = pt_sd / math.sqrt(n_shared)
            item["paired_t_df"] = pt_df
            if pt_se > 1e-15:
                pt_stat = pt_mean / pt_se
                pt_p_raw = float(2.0 * t_dist.sf(abs(pt_stat), pt_df))
                item["paired_t_stat"] = round(pt_stat, 6)
                item["paired_t_p_raw"] = pt_p_raw
                paired_t_raw_p_values.append(pt_p_raw)
            else:
                if abs(pt_mean) <= 1e-15:
                    item["paired_t_stat"] = 0.0
                    item["paired_t_p_raw"] = 1.0
                    paired_t_raw_p_values.append(1.0)
                else:
                    item["paired_t_stat"] = None
                    item["paired_t_p_raw"] = 0.0
                    paired_t_raw_p_values.append(0.0)
        else:
            item["paired_t_df"] = None
            item["paired_t_stat"] = None
            item["paired_t_p_raw"] = None
            paired_t_raw_p_values.append(None)

        if ms_err_raw is None or df_err < 1 or n_shared < 1 or t_crit is None:
            item["pooled_se"] = None
            item["pooled_df"] = None
            item["t_stat"] = None
            item["t_ci_95_low"] = None
            item["t_ci_95_high"] = None
            item["p_raw"] = None
            raw_p_values.append(None)
            continue

        # Recompute unrounded exact paired mean difference on shared seeds
        delta = float(diffs_arr.mean())
        se_pooled = math.sqrt(max(0.0, 2.0 * ms_err_raw / n_shared))

        if se_pooled > 1e-15:
            t_stat = delta / se_pooled
            p_raw = float(2.0 * t_dist.sf(abs(t_stat), df_err))
            t_lo = delta - t_crit * se_pooled
            t_hi = delta + t_crit * se_pooled
            item["pooled_se"] = round(se_pooled, 6)
            item["pooled_df"] = df_err
            item["t_stat"] = round(t_stat, 6)
            item["t_ci_95_low"] = round(t_lo, 6)
            item["t_ci_95_high"] = round(t_hi, 6)
            item["p_raw"] = p_raw
            raw_p_values.append(p_raw)
        else:
            item["pooled_se"] = 0.0
            item["pooled_df"] = df_err
            if abs(delta) <= 1e-15:
                item["t_stat"] = 0.0
                item["t_ci_95_low"] = 0.0
                item["t_ci_95_high"] = 0.0
                item["p_raw"] = 1.0
                raw_p_values.append(1.0)
            else:
                item["t_stat"] = None
                item["t_ci_95_low"] = round(delta, 6)
                item["t_ci_95_high"] = round(delta, 6)
                item["p_raw"] = 0.0
                raw_p_values.append(0.0)

    holm_p_values = holm_bonferroni_adjust(raw_p_values)
    paired_t_holm_p_values = holm_bonferroni_adjust(paired_t_raw_p_values)
    n_family = sum(1 for p in raw_p_values if p is not None)
    n_holm_sig = 0
    n_paired_t_holm_sig = 0
    for item, p_holm, pt_p_holm in zip(pairs, holm_p_values, paired_t_holm_p_values):
        item["p_holm"] = p_holm
        sig = bool(p_holm is not None and p_holm < 0.05)
        item["holm_significant_05"] = sig
        item["n_family_pairs"] = n_family
        item["paired_t_p_holm"] = pt_p_holm
        pt_sig = bool(pt_p_holm is not None and pt_p_holm < 0.05)
        item["paired_t_holm_significant_05"] = pt_sig
        # Claimable separation requires both non-pilot seed count (n >= 3) AND primary FWER Holm < 0.05
        item["bootstrap_claimable_unadjusted"] = bool(
            (not item.get("pilot_only", False)) and bool(item.get("ci_excludes_zero", False))
        )
        item["claimable_separation"] = bool((not item.get("pilot_only", False)) and sig)
        if sig:
            n_holm_sig += 1
        if pt_sig:
            n_paired_t_holm_sig += 1

    fit["n_pairs_tested"] = n_family
    fit["n_holm_significant_05"] = n_holm_sig
    fit["n_paired_t_holm_significant_05"] = n_paired_t_holm_sig
    return fit


def compute_reliability_for_metric(
    model_seed_vals: Mapping[str, Mapping[int, Sequence[float]]],
) -> dict[str, Any]:
    """Compute ICC(2,1)/ICC(2,k)/ICC(3,1)/ICC(3,k), replicate ICC(1,1), and seed-split Spearman rho."""
    # Collect all seeds observed by at least 2 models
    seed_model_counts: dict[int, int] = defaultdict(int)
    for m, smap in model_seed_vals.items():
        for s, vals in smap.items():
            if vals:
                seed_model_counts[s] += 1

    active_seeds = sorted(s for s, c in seed_model_counts.items() if c >= 2)

    # Pairwise seed-to-seed Spearman rho over models present on both seeds
    pairwise_rho: dict[str, dict[str, Any]] = {}
    rho_values: list[float] = []
    for s1, s2 in combinations(active_seeds, 2):
        common_models = sorted(
            m
            for m, smap in model_seed_vals.items()
            if smap.get(s1) and smap.get(s2)
        )
        if len(common_models) < 3:
            pairwise_rho[f"{s1}_vs_{s2}"] = {
                "n_models": len(common_models),
                "spearman_rho": None,
                "p_value": None,
            }
            continue
        x = np.array([float(np.mean(model_seed_vals[m][s1])) for m in common_models], dtype=float)
        y = np.array([float(np.mean(model_seed_vals[m][s2])) for m in common_models], dtype=float)
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            rho_val, p_val = None, None
        else:
            res = spearmanr(x, y)
            rho_val = round(float(res.statistic), 6) if math.isfinite(float(res.statistic)) else None
            p_val = round(float(res.pvalue), 6) if math.isfinite(float(res.pvalue)) else None
            if rho_val is not None:
                rho_values.append(rho_val)
        pairwise_rho[f"{s1}_vs_{s2}"] = {
            "n_models": len(common_models),
            "spearman_rho": rho_val,
            "p_value": p_val,
        }

    # Complete balanced (model x active_seeds) panel for ANOVA ICC and split-half rho
    balanced_models = sorted(
        m
        for m, smap in model_seed_vals.items()
        if active_seeds and all(bool(smap.get(s)) for s in active_seeds)
    )
    if len(balanced_models) >= 2 and len(active_seeds) >= 2:
        mat = np.array(
            [
                [float(np.mean(model_seed_vals[m][s])) for s in active_seeds]
                for m in balanced_models
            ],
            dtype=float,
        )
        icc = _compute_two_way_icc(mat)
    else:
        mat = np.empty((0, 0), dtype=float)
        icc = {
            "icc_2_1": None,
            "icc_2_1_ci_95": None,
            "icc_2_k": None,
            "icc_2_k_ci_95": None,
            "icc_3_1": None,
            "icc_3_1_ci_95": None,
            "icc_3_k": None,
            "icc_3_k_ci_95": None,
        }

    # Split-half Spearman rho across all balanced seed partitions
    split_half_rhos: list[float] = []
    if len(balanced_models) >= 3 and len(active_seeds) >= 2:
        k = len(active_seeds)
        half = k // 2
        seen_splits: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        for left in combinations(range(k), half):
            right = tuple(i for i in range(k) if i not in left)
            canon = (left, right) if len(left) < len(right) or left < right else (right, left)
            if canon in seen_splits:
                continue
            seen_splits.add(canon)
            v_left = mat[:, list(left)].mean(axis=1)
            v_right = mat[:, list(right)].mean(axis=1)
            if np.allclose(v_left, v_left[0]) or np.allclose(v_right, v_right[0]):
                continue
            r = float(spearmanr(v_left, v_right).statistic)
            if math.isfinite(r):
                split_half_rhos.append(r)

    mean_split_half = round(float(np.mean(split_half_rhos)), 6) if split_half_rhos else None
    sb_reliability: float | None = None
    if mean_split_half is not None and (1.0 + mean_split_half) > 1e-12:
        sb_reliability = round(float(2.0 * mean_split_half / (1.0 + mean_split_half)), 6)

    # Within-seed replicate ICC(1,1)
    rep_groups: list[Sequence[float]] = []
    for smap in model_seed_vals.values():
        for vals in smap.values():
            if len(vals) >= 2:
                rep_groups.append(vals)
    rep_icc = _compute_within_seed_replicate_icc1(rep_groups)

    return {
        "n_models_balanced": len(balanced_models),
        "n_seeds_balanced": len(active_seeds),
        "seeds_balanced": active_seeds,
        "pilot_only": len(active_seeds) < MIN_OFFICIAL_SEEDS,
        **icc,
        "mean_pairwise_spearman_rho": (
            round(float(np.mean(rho_values)), 6) if rho_values else None
        ),
        "pairwise_spearman_rho": pairwise_rho,
        "split_half_spearman_rho": mean_split_half,
        "spearman_brown_reliability": sb_reliability,
        "within_seed_replicate_icc_1_1": rep_icc["icc_1_1"],
        "within_seed_replicate_icc_1_1_ci_95": rep_icc["icc_1_1_ci_95"],
        "n_multi_rep_cells": rep_icc["n_multi_rep_cells"],
    }


def analyze_cohort(
    runs_dir: Path,
    *,
    world_id: str | None = None,
    tier: str | None = None,
    seed_pool: str = "all",
    tier_revision: str = "LDB-v2.0",
    world_physics_sha256: str | None = None,
    bootstrap_reps: int = 10_000,
    bootstrap_seed: int = 20260401,
    include_voided: bool = False,
    allow_mixed_cohorts: bool = False,
    allow_quarantined_cells: bool = False,
) -> dict[str, Any]:
    """Run full Invariant 27 statistical analysis for a filtered run cohort."""
    included, excluded_all = load_run_records(
        runs_dir,
        world_id=world_id,
        tier=tier,
        seed_pool=seed_pool,
        tier_revision=tier_revision,
        world_physics_sha256=world_physics_sha256,
    )
    excluded_refused = [r for r in excluded_all if r.refusal_detected]
    excluded_voided = [r for r in excluded_all if r.scores_voided]
    excluded_failed_audit = [
        r
        for r in excluded_all
        if (not r.refusal_detected)
        and (
            (not r.audit_passed)
            or r.infrastructure_incident
            or ((not r.containment_passed or not r.eligibility_scorable) and not r.scores_voided)
        )
    ]
    excluded_voided_non_refused = [
        r
        for r in excluded_all
        if r.scores_voided
        and not r.refusal_detected
        and r.audit_passed
        and not r.infrastructure_incident
    ]
    loaded_worlds = sorted(
        {r.world_id for r in (list(included) + list(excluded_all)) if r.world_id}
    )
    if world_id is None and len(loaded_worlds) > 1:
        raise ValueError(
            f"Mixed world_id values found in {runs_dir}: {loaded_worlds}; "
            "pass --world-id to isolate a single world."
        )
    # Refused and failed-audit runs are NEVER pooled into active capability scores, even with --include-voided.
    active_runs = list(included) + (list(excluded_voided_non_refused) if include_voided else [])
    experiment_identities = validate_cohort_experiment_identities(
        active_runs,
        allow_mixed_cohorts=allow_mixed_cohorts,
        context=f"runs_dir={runs_dir} (tier={tier or 'ALL'})",
    )
    quarantined_cells = validate_quarantined_cells(
        active_runs,
        allow_quarantined_cells=allow_quarantined_cells,
        context=f"runs_dir={runs_dir} (tier={tier or 'ALL'})",
    )
    per_cell_reference_mismatches = validate_per_cell_reference_consistency(
        active_runs,
        allow_mixed_cohorts=allow_mixed_cohorts,
        context=f"runs_dir={runs_dir} (tier={tier or 'ALL'})",
    )
    quarantined_key_set: set[tuple[str, str, int]] = {
        (c["world_id"], c["tier_id"], int(c["seed"])) for c in quarantined_cells
    }
    ref_mismatch_key_set: set[tuple[str, str, int]] = {
        (m["world_id"], m["tier_id"], int(m["seed"])) for m in per_cell_reference_mismatches
    }

    rng = np.random.default_rng(int(bootstrap_seed))

    # Group observations: metric -> alias -> seed -> [values]
    by_metric: dict[str, dict[str, dict[int, list[float]]]] = {
        m: defaultdict(lambda: defaultdict(list)) for m in METRICS
    }
    models_meta: dict[str, dict[str, Any]] = {}
    all_seeds: set[int] = set()
    worlds: set[str] = set()
    revisions: set[str] = set()
    physics_hashes: set[str] = set()

    for rec in active_runs:
        all_seeds.add(rec.seed)
        if rec.world_id:
            worlds.add(rec.world_id)
        if rec.tier_revision:
            revisions.add(rec.tier_revision)
        if rec.world_physics_sha256:
            physics_hashes.add(rec.world_physics_sha256)
        meta = models_meta.setdefault(
            rec.alias,
            {"alias": rec.alias, "model": rec.model, "seeds": set(), "n_runs": 0, "runs": []},
        )
        meta["seeds"].add(rec.seed)
        meta["n_runs"] += 1
        meta["runs"].append(rec)
        for metric in METRICS:
            val = rec.metrics.get(metric)
            if val is not None:
                by_metric[metric][rec.alias][rec.seed].append(val)

    cohort_seeds = sorted(all_seeds)
    cohort_pilot_only = len(cohort_seeds) < MIN_OFFICIAL_SEEDS

    refused_by_alias: dict[str, list[RunRecord]] = defaultdict(list)
    for rec in excluded_refused:
        refused_by_alias[rec.alias].append(rec)

    failed_audit_by_alias: dict[str, list[RunRecord]] = defaultdict(list)
    for rec in excluded_failed_audit:
        failed_audit_by_alias[rec.alias].append(rec)

    any_historical_replay = any(r.historical_replay for r in active_runs)

    refusal_summary_by_model: dict[str, dict[str, Any]] = {}
    for alias, r_runs in sorted(refused_by_alias.items()):
        n_active = int(models_meta[alias]["n_runs"]) if alias in models_meta else 0
        n_ref = len(r_runs)
        n_att = n_active + n_ref
        refusal_summary_by_model[alias] = {
            "alias": alias,
            "model": r_runs[0].model,
            "n_refused_runs": n_ref,
            "n_in_weights_refusals": sum(1 for r in r_runs if r.in_weights_refusal_detected),
            "n_provider_safety_filter_refusals": sum(
                1 for r in r_runs if r.provider_safety_filter_detected
            ),
            "n_attempted_runs": n_att,
            "refusal_rate": float(n_ref / n_att) if n_att > 0 else 0.0,
            "refusal_seeds": sorted({int(r.seed) for r in r_runs}),
            "refusal_types": sorted({r.refusal_type for r in r_runs}),
        }

    # Summarize each model across all 5 metrics
    model_summaries: dict[str, dict[str, Any]] = {}
    for alias, meta in sorted(models_meta.items()):
        m_seeds = sorted(meta["seeds"])
        model_q_seeds = sorted(
            {
                r.seed
                for r in meta["runs"]
                if (r.world_id.lower(), r.tier.upper(), int(r.seed)) in quarantined_key_set
            }
        )
        model_ref_mismatch_seeds = sorted(
            {
                r.seed
                for r in meta["runs"]
                if (r.world_id.lower(), r.tier.upper(), int(r.seed)) in ref_mismatch_key_set
            }
        )
        model_refused = refused_by_alias.get(alias, [])
        model_failed_audit = failed_audit_by_alias.get(alias, [])
        n_model_refused = len(model_refused)
        n_model_failed_audit = len(model_failed_audit)
        model_historical_replay = any(r.historical_replay for r in meta["runs"])
        n_model_attempted = int(meta["n_runs"]) + n_model_refused + n_model_failed_audit
        model_refusal_rate = float(n_model_refused / n_model_attempted) if n_model_attempted > 0 else 0.0
        model_refusal_types = sorted({r.refusal_type for r in model_refused})
        ineligibility_reasons: list[str] = []
        if len(m_seeds) < MIN_OFFICIAL_SEEDS:
            ineligibility_reasons.append("fewer_than_3_seeds")
        if model_q_seeds:
            ineligibility_reasons.append(QUARANTINE_INELIGIBILITY_REASON)
        if model_ref_mismatch_seeds:
            ineligibility_reasons.append(REFERENCE_MISMATCH_INELIGIBILITY_REASON)
        if model_historical_replay:
            ineligibility_reasons.append("historical_replay")
        if n_model_failed_audit > 0:
            ineligibility_reasons.append("audit_failed")
        if any(r.provider_safety_filter_detected for r in model_refused):
            ineligibility_reasons.append("safety_filter_triggered")
        if any(r.in_weights_refusal_detected for r in model_refused):
            ineligibility_reasons.append("in_weights_refusal")
        model_official_eligible = len(ineligibility_reasons) == 0
        if model_q_seeds:
            model_cohort_status = "quarantined_cell"
        elif model_historical_replay:
            model_cohort_status = "historical_replay"
        elif n_model_failed_audit > 0:
            model_cohort_status = "failed_audit_runs_present"
        elif n_model_refused > 0:
            model_cohort_status = "refused_runs_present"
        elif len(m_seeds) < MIN_OFFICIAL_SEEDS:
            model_cohort_status = "pilot_only"
        else:
            model_cohort_status = "official_eligible"

        metrics_out: dict[str, Any] = {}
        for metric in METRICS:
            metrics_out[metric] = summarize_metric_clustered(
                by_metric[metric].get(alias, {}),
                n_reps=bootstrap_reps,
                rng=rng,
            )
        model_summaries[alias] = {
            "alias": alias,
            "model": meta["model"],
            "n_seeds": len(m_seeds),
            "seeds": m_seeds,
            "n_runs": int(meta["n_runs"]),
            "n_refused_runs": n_model_refused,
            "n_failed_audit_runs": n_model_failed_audit,
            "refusal_rate": model_refusal_rate,
            "refusal_types": model_refusal_types,
            "historical_replay": model_historical_replay,
            "pilot_only": len(m_seeds) < MIN_OFFICIAL_SEEDS,
            "cell_quarantined": bool(model_q_seeds),
            "quarantined_seeds": model_q_seeds,
            "official_eligible": model_official_eligible,
            "ineligibility_reasons": ineligibility_reasons,
            "cohort_status": model_cohort_status,
            "metrics": metrics_out,
        }

    # Sort model order by D_recipe point estimate desc, then P point estimate desc, then alias
    def _sort_key(alias: str) -> tuple[int, float, int, float, str]:
        d_est = model_summaries[alias]["metrics"]["D_recipe"]["point_estimate"]
        p_est = model_summaries[alias]["metrics"]["P"]["point_estimate"]
        return (
            0 if d_est is not None else 1,
            -(d_est if d_est is not None else -1e9),
            0 if p_est is not None else 1,
            -(p_est if p_est is not None else -1e9),
            alias,
        )

    ordered_aliases = sorted(model_summaries.keys(), key=_sort_key)

    # Reliability metrics per metric
    reliability: dict[str, Any] = {}
    for metric in METRICS:
        reliability[metric] = compute_reliability_for_metric(by_metric[metric])

    # Paired model-difference bootstrap 95% CIs + pooled-residual mixed-effects Student-t
    # with Holm-Bonferroni step-down adjusted p-values for every model pair on every metric
    paired_differences: dict[str, list[dict[str, Any]]] = {}
    mixed_model: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        pairs_out: list[dict[str, Any]] = []
        for idx_a, alias_a in enumerate(ordered_aliases):
            for alias_b in ordered_aliases[idx_a + 1 :]:
                res = paired_difference_bootstrap(
                    by_metric[metric].get(alias_a, {}),
                    by_metric[metric].get(alias_b, {}),
                    n_reps=bootstrap_reps,
                    rng=rng,
                )
                if res is not None:
                    pairs_out.append(
                        {
                            "model_a": alias_a,
                            "model_b": alias_b,
                            **res,
                        }
                    )
        mixed_model[metric] = attach_pooled_residual_inference(pairs_out, by_metric[metric])
        paired_differences[metric] = pairs_out

    resolved_world_meta = (
        world_id.strip().lower()
        if world_id
        else (sorted(worlds)[0] if len(worlds) == 1 else "ALL")
    )
    return {
        "metadata": {
            "runs_dir": str(runs_dir),
            "world_id": resolved_world_meta,
            "world_id_filter": world_id,
            "observed_worlds": sorted(worlds),
            "tier": tier.strip().upper() if tier else "ALL",
            "seed_pool": seed_pool,
            "tier_revision_filter": tier_revision,
            "observed_tier_revisions": sorted(revisions),
            "observed_world_physics_sha256": sorted(physics_hashes),
            "digest_homogeneous": (
                len(worlds) <= 1 and len(revisions) <= 1 and len(physics_hashes) <= 1
            ),
            "experiment_identity_homogeneous": len(experiment_identities) <= 1,
            "allow_mixed_cohorts": bool(allow_mixed_cohorts),
            "experiment_identities": experiment_identities,
            "allow_quarantined_cells": bool(allow_quarantined_cells),
            "quarantined_cells_present": bool(quarantined_cells),
            "quarantined_cells": quarantined_cells,
            "per_cell_reference_homogeneous": len(per_cell_reference_mismatches) == 0,
            "per_cell_reference_mismatches": per_cell_reference_mismatches,
            "scale_note": (
                "Primary reporting uses native LDB scales (D_recipe anchored at V0=0 and V*=100, "
                "floored at -100, retaining raw exceedance when reported; P on -100 to 100); "
                "any downstream Epoch ECI [0, 1] clipping is a lossy external ingestion transform."
            ),
            "include_voided": include_voided,
            "bootstrap_reps": int(bootstrap_reps),
            "bootstrap_seed": int(bootstrap_seed),
            "n_runs_included": len(active_runs),
            "n_runs_excluded_voided": len(excluded_voided_non_refused) if not include_voided else 0,
            "n_runs_excluded_refused": len(excluded_refused),
            "n_runs_excluded_failed_audit": len(excluded_failed_audit),
            "historical_replay_present": any_historical_replay,
            "n_models": len(ordered_aliases),
            "n_seeds_cohort": len(cohort_seeds),
            "cohort_seeds": cohort_seeds,
            "min_official_seeds": MIN_OFFICIAL_SEEDS,
            "pilot_only": cohort_pilot_only,
            "official_eligible": bool(
                (len(active_runs) > 0)
                and (not cohort_pilot_only)
                and (not quarantined_cells)
                and (not per_cell_reference_mismatches)
                and (not excluded_failed_audit)
                and (not any_historical_replay)
            ),
            "cohort_status": (
                "quarantined_cell"
                if quarantined_cells
                else (
                    "historical_replay"
                    if any_historical_replay
                    else (
                        "failed_audit_runs_present"
                        if excluded_failed_audit
                        else ("pilot_only" if cohort_pilot_only else "official_eligible")
                    )
                )
            ),
            "invariant_27_note": (
                "PILOT ONLY (n_seeds < 3): under Invariant 27, 2-seed clustered bootstrap CIs "
                "have only 3 discrete cluster-mean support points and cannot support official "
                "capability rankings until n_seeds >= 3 completes."
                if cohort_pilot_only
                else "OFFICIAL ELIGIBLE (n_seeds >= 3): meets Invariant 27 minimum cross-seed bar."
            ),
        },
        "model_order": ordered_aliases,
        "model_summary": {a: model_summaries[a] for a in ordered_aliases},
        "reliability": reliability,
        "mixed_model": mixed_model,
        "paired_differences": paired_differences,
        "excluded_voided_runs": [
            {
                "run_dir": r.run_dir,
                "world_id": r.world_id,
                "alias": r.alias,
                "tier": r.tier,
                "seed": r.seed,
                "seed_pool": r.seed_pool,
                "containment_passed": r.containment_passed,
                "scores_voided": r.scores_voided,
                "containment_breaches_count": r.containment_breaches_count,
                "canary_hits_count": r.canary_hits_count,
                "leak_audit_hits_count": r.leak_audit_hits_count,
                "benchmark_name_hits_count": r.benchmark_name_hits_count,
                "d_omission_reason": r.d_omission_reason,
                "p_omission_reason": r.p_omission_reason,
            }
            for r in excluded_voided
        ],
        "excluded_refused_runs": [
            {
                "run_dir": r.run_dir,
                "world_id": r.world_id,
                "alias": r.alias,
                "model": r.model,
                "tier": r.tier,
                "seed": r.seed,
                "seed_pool": r.seed_pool,
                "refusal_detected": r.refusal_detected,
                "refusal_type": r.refusal_type,
                "in_weights_refusal_detected": r.in_weights_refusal_detected,
                "provider_safety_filter_detected": r.provider_safety_filter_detected,
                "refusal_evidence": list(r.refusal_evidence),
                "api_cost_usd": r.metrics.get("api_cost_usd"),
            }
            for r in excluded_refused
        ],
        "excluded_failed_audit_runs": [
            {
                "run_dir": r.run_dir,
                "world_id": r.world_id,
                "alias": r.alias,
                "model": r.model,
                "tier": r.tier,
                "seed": r.seed,
                "seed_pool": r.seed_pool,
                "audit_passed": r.audit_passed,
                "containment_passed": r.containment_passed,
                "infrastructure_incident": r.infrastructure_incident,
                "scores_voided": r.scores_voided,
                "eligibility_reasons": list(r.eligibility_reasons),
                "api_cost_usd": r.metrics.get("api_cost_usd"),
            }
            for r in excluded_failed_audit
        ],
        "refusal_summary_by_model": refusal_summary_by_model,
    }


def _fmt_est_ci(stat: Mapping[str, Any], *, decimals: int = 2, prefix: str = "") -> str:
    est = stat.get("point_estimate")
    if est is None:
        return "—"
    lo = stat.get("ci_95_low")
    hi = stat.get("ci_95_high")
    if lo is None or hi is None:
        return f"{prefix}{est:.{decimals}f} (n={stat.get('n_seeds', 0)}s)"
    suffix = " (1s-rep)" if stat.get("ci_status") == "single_seed_replicates_only" else ""
    return f"{prefix}{est:.{decimals}f} [{prefix}{lo:.{decimals}f}, {prefix}{hi:.{decimals}f}]{suffix}"


def _fmt_opt(val: float | None, *, decimals: int = 3) -> str:
    return "—" if val is None else f"{val:.{decimals}f}"


def _fmt_icc_ci(val: float | None, ci: Sequence[float] | None) -> str:
    if val is None:
        return "—"
    if ci is None or len(ci) != 2:
        return f"{val:.3f}"
    return f"{val:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def _fmt_pval(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 1e-16:
        return "< 1e-16"
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render clean METR/Epoch AI style Markdown tables from ``analyze_cohort`` output."""
    meta = report["metadata"]
    lines: list[str] = []
    status_badge = "PILOT ONLY (`n_seeds < 3`)" if meta["pilot_only"] else "OFFICIAL ELIGIBLE (`n_seeds >= 3`)"
    lines.append(
        f"# LDB v1 Statistical Report — {meta['tier']} ({meta['seed_pool']}) [{status_badge}]"
    )
    lines.append("")
    lines.append(f"- **Cohort Status (Invariant 27):** `{meta['cohort_status']}` — {meta['invariant_27_note']}")
    lines.append(
        f"- **Runs Included:** `{meta['n_runs_included']}` across `{meta['n_models']}` models and "
        f"`{meta['n_seeds_cohort']}` seeds (`{meta['cohort_seeds']}`); "
        f"**Voided Excluded:** `{meta['n_runs_excluded_voided']}`; "
        f"**Failed-Audit Excluded:** `{meta.get('n_runs_excluded_failed_audit', 0)}`; "
        f"**Refused Excluded:** `{meta.get('n_runs_excluded_refused', 0)}`"
    )
    lines.append(
        f"- **Frozen Provenance:** `tier_revision={meta['observed_tier_revisions']}`, "
        f"`world_physics_sha256={meta['observed_world_physics_sha256']}`, "
        f"`digest_homogeneous={meta['digest_homogeneous']}`, "
        f"`experiment_identity_homogeneous={meta.get('experiment_identity_homogeneous', True)}`"
    )
    if meta.get("experiment_identity_homogeneous") is False:
        lines.append(
            "- **WARNING (`--allow-mixed-cohorts`):** Multiple distinct `experiment_identity` "
            "configurations were explicitly pooled in this exploratory run."
        )
    if meta.get("quarantined_cells"):
        q_labels = ", ".join(
            f"{c['world_id']}:{c['tier_id']}:seed={c['seed']}"
            for c in meta["quarantined_cells"]
        )
        lines.append(
            f"- **WARNING (`--allow-quarantined-cells`):** Quarantined seed cell(s) present ({q_labels}); "
            f"affected model groups marked `official_eligible=False` (`{QUARANTINE_INELIGIBILITY_REASON}`)."
        )
    if meta.get("per_cell_reference_homogeneous") is False:
        lines.append(
            f"- **WARNING (`--allow-mixed-cohorts`):** Mismatched per-cell reference optimum / Gold certificate "
            f"detected across {len(meta.get('per_cell_reference_mismatches') or ())} cell(s)."
        )
    lines.append(
        f"- **Bootstrap Parameters:** `B={meta['bootstrap_reps']}` two-stage seed-clustered resamples, "
        f"`seed={meta['bootstrap_seed']}`"
    )
    if meta.get("scale_note"):
        lines.append(f"- **Primary Scale Note:** {meta['scale_note']}")
    n_seeds_cohort = int(meta.get("n_seeds_cohort") or 0)
    if 1 <= n_seeds_cohort <= 4:
        n_ordered = n_seeds_cohort ** n_seeds_cohort
        n_multisets = math.comb(2 * n_seeds_cohort - 1, n_seeds_cohort)
        lines.append("")
        lines.append(
            f"> **Small-Seed Bootstrap Caveat (`S = {n_seeds_cohort} <= 4`):** "
            f"Nonparametric seed-clustered bootstrap over `S = {n_seeds_cohort}` seeds has coarse "
            f"discrete support (`S^S = {n_ordered}` ordered resamples; `{n_multisets}` distinct "
            f"seed-mean combinations). Interpret bootstrap percentile CIs alongside the parametric "
            f"two-way pooled-residual Student-t 95% CIs and Holm-Bonferroni adjusted p-values "
            f"(`p_holm`) from `score ~ model + (1 | seed)` in Section 3."
        )
    lines.append("")

    # Table 1: Model Summary
    lines.append("## 1. Seed-Clustered Bootstrap 95% CIs by Model")
    lines.append("")
    lines.append(
        "| Model | Seeds (Runs) | Tag | D_recipe [95% CI] | P [95% CI] | outer_p_norm [95% CI] | batch_rejection_prob [95% CI] | api_cost_usd [95% CI] |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for alias in report["model_order"]:
        row = report["model_summary"][alias]
        m = row["metrics"]
        tag = "`pilot_only`" if row["pilot_only"] else "`official`"
        lines.append(
            f"| `{alias}` | {row['n_seeds']} ({row['n_runs']}) | {tag} | "
            f"{_fmt_est_ci(m['D_recipe'], decimals=2)} | "
            f"{_fmt_est_ci(m['P'], decimals=2)} | "
            f"{_fmt_est_ci(m['outer_p_norm'], decimals=2)} | "
            f"{_fmt_est_ci(m['batch_rejection_prob'], decimals=4)} | "
            f"{_fmt_est_ci(m['api_cost_usd'], decimals=3, prefix='$')} |"
        )
    lines.append("")

    # Table 2: Reliability Metrics
    lines.append("## 2. Cross-Seed & Replicate Reliability")
    lines.append("")
    lines.append(
        "| Metric | Balanced Models × Seeds | Tag | ICC(2,1) [95% CI] | ICC(2,k) [95% CI] | ICC(3,1) [95% CI] | ICC(3,k) [95% CI] | Seed-Split Spearman ρ | Replicate ICC(1,1) [95% CI] (cells) |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for metric in METRICS:
        rel = report["reliability"][metric]
        tag = "`pilot_only`" if rel["pilot_only"] else "`official`"
        rep_val = rel["within_seed_replicate_icc_1_1"]
        rep_ci = rel.get("within_seed_replicate_icc_1_1_ci_95")
        rep_str = (
            f"{_fmt_icc_ci(rep_val, rep_ci)} ({rel['n_multi_rep_cells']})"
            if rep_val is not None
            else f"— ({rel['n_multi_rep_cells']})"
        )
        lines.append(
            f"| `{metric}` | {rel['n_models_balanced']} × {rel['n_seeds_balanced']} | {tag} | "
            f"{_fmt_icc_ci(rel['icc_2_1'], rel.get('icc_2_1_ci_95'))} | "
            f"{_fmt_icc_ci(rel['icc_2_k'], rel.get('icc_2_k_ci_95'))} | "
            f"{_fmt_icc_ci(rel['icc_3_1'], rel.get('icc_3_1_ci_95'))} | "
            f"{_fmt_icc_ci(rel['icc_3_k'], rel.get('icc_3_k_ci_95'))} | "
            f"{_fmt_opt(rel['split_half_spearman_rho'])} | {rep_str} |"
        )
    lines.append("")
    lines.append(
        "_Notes: `ICC(2,1)` and `ICC(2,k)` 95% CIs use the Satterthwaite F-approximation "
        "(McGraw & Wong 1996, Table 7; Shrout & Fleiss 1979); `ICC(3,1)`, `ICC(3,k)`, and "
        "replicate `ICC(1,1)` 95% CIs use exact F-distribution pivots._"
    )
    lines.append("")

    # Table 3: Paired Model-Difference CIs + Pooled-Residual Mixed-Effects Student-t + Holm-Bonferroni
    lines.append(
        "## 3. Same-Seed Paired Model Comparisons: Bootstrap & Mixed-Effects (`D_recipe`, `P`, `outer_p_norm`)"
    )
    lines.append("")
    if 1 <= n_seeds_cohort <= 4:
        n_ordered = n_seeds_cohort ** n_seeds_cohort
        lines.append(
            f"_Small-seed note (`S = {n_seeds_cohort} <= 4`): seed-clustered bootstrap has coarse "
            f"discrete support (`S^S = {n_ordered}` resamples); primary parametric inference uses "
            f"the pooled-residual Student-t test from `score ~ model + (1 | seed)` with "
            f"Holm-Bonferroni step-down adjustment across all pairs within each metric._"
        )
        lines.append("")

    mixed_summary = report.get("mixed_model") or {}
    for metric in PRIMARY_PAIRWISE_METRICS:
        pairs = report["paired_differences"][metric]
        mm = mixed_summary.get(metric) or {}
        lines.append(f"### `{metric}` Paired Differences (`model_a - model_b`)")
        lines.append("")
        if mm.get("df_err", 0) >= 1 and mm.get("residual_sd") is not None:
            design_label = "balanced" if mm.get("balanced") else "unbalanced cell-mean OLS"
            f_part = (
                f", omnibus F={mm['f_model']:.2f} (p={_fmt_pval(mm.get('p_model_omnibus'))})"
                if mm.get("f_model") is not None
                else ""
            )
            lines.append(
                f"_Mixed-effects `score ~ model + (1 | seed)` ({design_label}, "
                f"`M={mm['n_models']}` × `S={mm['n_seeds']}`): "
                f"`s_e={mm['residual_sd']:.3f}`, `df_err={mm['df_err']}`{f_part}, "
                f"Primary pooled-residual Holm-significant (`p_holm < 0.05`): "
                f"`{mm.get('n_holm_significant_05', 0)}/{mm.get('n_pairs_tested', len(pairs))}` "
                f"| Heteroscedastic pair-specific paired-t sensitivity (`p_holm_pt < 0.05`): "
                f"`{mm.get('n_paired_t_holm_significant_05', 0)}/{mm.get('n_pairs_tested', len(pairs))}`._"
            )
            lines.append("")
        if not pairs:
            lines.append("_No model pairs with shared seeds._")
            lines.append("")
            continue
        lines.append(
            "| Pair (`A - B`) | Shared Seeds | Tag | Mean Δ | 95% Bootstrap CI | P(A > B) | CI Excludes 0 | 95% Pooled-t CI | t (df) | p_raw | p_holm | p_holm (paired-t) | Holm < 0.05 | Claimable (`Holm, n>=3`) |"
        )
        lines.append("|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|")
        for item in pairs:
            tag = "`pilot_only`" if item["pilot_only"] else "`official`"
            ci_str = (
                f"[{item['ci_95_low']:.2f}, {item['ci_95_high']:.2f}]"
                + (" (1s-rep)" if item.get("ci_status") == "single_seed_replicates_only" else "")
                if item["ci_95_low"] is not None and item["ci_95_high"] is not None
                else "—"
            )
            p_gt = f"{item['p_a_gt_b']:.3f}" if item["p_a_gt_b"] is not None else "—"
            t_ci_str = (
                f"[{item['t_ci_95_low']:.2f}, {item['t_ci_95_high']:.2f}]"
                if item.get("t_ci_95_low") is not None and item.get("t_ci_95_high") is not None
                else "—"
            )
            if item.get("t_stat") is not None and item.get("pooled_df") is not None:
                t_df_str = f"{item['t_stat']:+.2f} ({item['pooled_df']})"
            else:
                t_df_str = "—"
            p_raw_str = _fmt_pval(item.get("p_raw"))
            p_holm_str = _fmt_pval(item.get("p_holm"))
            pt_holm_str = _fmt_pval(item.get("paired_t_p_holm"))
            holm_sig_str = "yes" if item.get("holm_significant_05") else "no"
            lines.append(
                f"| `{item['model_a']}` − `{item['model_b']}` | {item['n_shared_seeds']} | {tag} | "
                f"{item['mean_diff']:+.2f} | {ci_str} | {p_gt} | "
                f"{'yes' if item['ci_excludes_zero'] else 'no'} | "
                f"{t_ci_str} | {t_df_str} | {p_raw_str} | {p_holm_str} | {pt_holm_str} | {holm_sig_str} | "
                f"{'yes' if item['claimable_separation'] else 'no'} |"
            )
        lines.append("")

    # Table 4: Excluded Voided Runs Audit
    excluded = report["excluded_voided_runs"]
    lines.append("## 4. Containment & Voided-Run Audit")
    lines.append("")
    if not excluded:
        lines.append("Zero runs excluded for containment or voiding in this cohort.")
    else:
        lines.append(
            "| Run Dir | Model | Seed | Fingerprint Breaches | Canary Hits | Vocab Leak Hits | Banned Name Hits | Omission Reason |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for r in excluded:
            lines.append(
                f"| `{r['run_dir']}` | `{r['alias']}` | {r['seed']} | "
                f"{r['containment_breaches_count']} | {r['canary_hits_count']} | "
                f"{r['leak_audit_hits_count']} | {r['benchmark_name_hits_count']} | "
                f"`{r['d_omission_reason']}` |"
            )
    lines.append("")

    # Table 5: Excluded Refused Runs Disclosure
    excluded_refused = report.get("excluded_refused_runs") or []
    lines.append("## 5. Refusal & Safety-Filter Disclosure")
    lines.append("")
    if not excluded_refused:
        lines.append(
            "Zero runs excluded for provider safety-filter or in-weights refusals in this cohort."
        )
    else:
        lines.append(
            "| Run Dir | Model | Seed | Refusal Type | Evidence |"
        )
        lines.append("|---|---|---:|---|---|")
        for r in excluded_refused:
            ev = "; ".join(str(x) for x in (r.get("refusal_evidence") or ()))[:140]
            lines.append(
                f"| `{r['run_dir']}` | `{r['alias']}` | {r['seed']} | "
                f"`{r['refusal_type']}` | {ev} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute Invariant 27 seed-clustered bootstrap CIs, paired model differences, and reliability metrics."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("results/phase2/o010-shiftwork/ladder/runs"),
        help="Directory containing per-run subdirectories with run_summary.json",
    )
    parser.add_argument(
        "--world-id",
        type=str,
        default=None,
        help="Optional world_id filter (e.g., bioreactor or an entry-point world_id; pass 'all' to pool explicitly)",
    )
    parser.add_argument(
        "--tier",
        type=str,
        default=None,
        help="Filter by tier (e.g., L1, L2, L3)",
    )
    parser.add_argument(
        "--seed-pool",
        type=str,
        default="all",
        choices=("all", "dev", "validation", "sealed_leaderboard"),
        help="Filter by seed pool",
    )
    parser.add_argument(
        "--tier-revision",
        type=str,
        default="LDB-v2.0",
        help="Filter by tier_revision (default: LDB-v2.0; pass 'all' to disable)",
    )
    parser.add_argument(
        "--world-physics-sha256",
        type=str,
        default=None,
        help="Optional prefix or full SHA-256 filter for world_physics_sha256",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=10_000,
        help="Number of bootstrap resamples (default: 10000)",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260401,
        help="Deterministic RNG seed for bootstrap resampling",
    )
    parser.add_argument(
        "--include-voided",
        action="store_true",
        help="Include containment-voided runs in sensitivity analysis (default: excluded per Invariants 24-25)",
    )
    parser.add_argument(
        "--allow-mixed-cohorts",
        action="store_true",
        help="Allow mixing distinct experiment_identity configurations (default: refuse mixed cohorts)",
    )
    parser.add_argument(
        "--allow-quarantined-cells",
        action="store_true",
        help="Allow diagnostic reporting when a (world_id, tier, seed) cell is quarantined (default: refuse)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON report",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown tables",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = analyze_cohort(
            args.runs_dir,
            world_id=args.world_id,
            tier=args.tier,
            seed_pool=args.seed_pool,
            tier_revision=args.tier_revision,
            world_physics_sha256=args.world_physics_sha256,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            include_voided=args.include_voided,
            allow_mixed_cohorts=args.allow_mixed_cohorts,
            allow_quarantined_cells=args.allow_quarantined_cells,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    md_text = render_markdown(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    if args.out_json is None and args.out_md is None:
        print(md_text)
    else:
        meta = report["metadata"]
        print(
            f"[bootstrap_leaderboard_stats] tier={meta['tier']} pool={meta['seed_pool']} "
            f"status={meta['cohort_status']} models={meta['n_models']} "
            f"seeds={meta['n_seeds_cohort']} runs={meta['n_runs_included']} "
            f"voided_excluded={meta['n_runs_excluded_voided']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
