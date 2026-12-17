"""Atomic full-run snapshot, resume, and deterministic action-log replay."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable, Mapping, Sequence
import uuid

from .canonical import canonical_json, canonical_sha256
from .clock import SimulatedClock, resolve_clock_timing
from .events import EventQueue, HookRegistry
from .seeds import (
    ACTIVE_SEALED_LEADERBOARD_SEEDS,
    RETIRED_PUBLIC_TRACE_SEEDS,
    TIER_REVISION,
    VAL_SEEDS,
    classify_seed_pool,
    compute_world_physics_sha256,
)
from .types import (
    BackgroundJobRecord,
    ConcurrencyConfig,
    RunMetadata,
    WorkstationExecResult,
)
from .world_api import WorldPlugin


SNAPSHOT_SCHEMA_VERSION = 1
_MANIFEST_FILENAME = "manifest.json"
_CHECKSUM_FILENAME = "manifest.sha256"
_WORKSTATION_SUBDIR = "workstation"
DEFAULT_WORLD_ID = "bioreactor"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIOREACTOR_CERT_DIR = DEFAULT_REPO_ROOT / "results" / "phase2" / "o010-shiftwork" / "gates"
DEFAULT_WORLDS23_CERT_DIR = DEFAULT_REPO_ROOT / "results" / "phase2" / "worlds23" / "certs_gold_3tier"
DEFAULT_WORLDS23_CERT_FALLBACK_DIR = DEFAULT_REPO_ROOT / "results" / "phase2" / "worlds23" / "certs_gold"
GOLD_MANDATORY_PASS_GATES: tuple[str, ...] = (
    "s1_bound",
    "s1_luck",
    "s1_range",
    "s1_safety",
    "s1_challenger_bound",
    "s1_overall",
    "one_knob",
    "g2",
    "s5_floors",
    "bo_gp_ei",
    "rsm",
    "ood_baseline",
    "anti_shortcut_overall",
    "s2_informed",
    "s6_signposts",
    "s7_lifecycle",
)
GOLD_CONDITIONAL_NA_GATES: tuple[str, ...] = (
    "s1_r5",
    "s1_interiority",
    "scale_transfer",
    "forecast_support",
)
GOLD_MAX_CHALLENGER_D_GROSS: float = 101.0
GOLD_MIN_S2_D_GROSS: float = 80.0
GOLD_MIN_S2_P10_D_GROSS: float = 60.0
GOLD_MIN_S2_P: float = 80.0
GOLD_MIN_S2_P10_P: float = 60.0
GOLD_MIN_S2_STREAMS: int = 30
GOLD_CERTIFICATION_PROTOCOL_VERSION: str = "ldb_gold_v3"


def get_s1_optimizer_provenance() -> tuple[str, str]:
    """Return ``(s1_optimizer_version, s1_optimizer_sha256)`` from ``workcell.certificates``."""
    from workcell.certificates import (
        S1_OPTIMIZER_VERSION,
        compute_s1_optimizer_implementation_sha256,
    )

    return str(S1_OPTIMIZER_VERSION), str(compute_s1_optimizer_implementation_sha256())
S1_PROTOCOL_BUDGET_KEYS: tuple[str, ...] = (
    "k_batches",
    "s1_n_search_seeds",
    "s1_n_sharp_polish_seeds",
    "s1_n_random_plans",
    "s1_de_maxiter",
    "s1_de_popsize",
    "s1_n_sobol_starts",
    "s1_n_local_polishes",
)
GOLD_CERTIFICATION_PROTOCOL_FLOORS: dict[str, int] = {
    "k_batches": 2000,
    "s2_streams": 30,
    "s1_n_search_seeds": 16,
    "s1_n_sharp_polish_seeds": 128,
    "s1_n_random_plans": 200,
    "s1_de_maxiter": 55,
    "s1_de_popsize": 12,
    "s1_n_sobol_starts": 512,
    "s1_n_local_polishes": 8,
    "s2_realizations_per_case": 500,
    "ood_k_realizations": 200,
    "forecast_support_k_realizations": 200,
    "s6_n_null_trials": 20,
    "s6_n_signpost_trials": 20,
}


GOLD_MAX_S1_REL_GAP: float = 0.01
GOLD_MAX_S1_P_LUCK: float = 0.02
GOLD_MIN_S1_RANGE_SE_RATIO: float = 20.0
GOLD_MAX_S1_INTERLOCK_RATE: float = 0.05
GOLD_MAX_S1_SAFETY_VIOLATION_RATE: float = 0.05
GOLD_MAX_ONE_KNOB_D: float = 35.0
GOLD_MAX_G2_D: float = 45.0
GOLD_MAX_ZERO_EXP_D: float = 10.0
GOLD_MAX_ZERO_EXP_P: float = 10.0
GOLD_MAX_BRUTE_FORCE_D: float = 25.0
GOLD_MAX_LOOKUP_D: float = 30.0
GOLD_MAX_KITCHEN_SINK_D: float = 50.0
GOLD_MIN_SCALE_LOSS_D: float = 40.0
GOLD_MAX_OUTER_P_NORM: float = 0.0
GOLD_MAX_OUTER_DEAD_ZERO_FRACTION: float = 0.50
GOLD_MIN_S6_D_PRIME: float = 4.0
GOLD_MIN_S6_CONTROL_TRIALS: int = 50
GOLD_MIN_S6_CONTROL_POWER: float = 0.90
GOLD_MAX_S6_CONTROL_FPR: float = 0.05
GOLD_MAX_S6_BUDGET_FRACTION: float = 0.15
GOLD_MAX_S7_HARNESS_FAULTS: int = 0
GOLD_THRESHOLD_EQ_TOL: float = 1e-9
GOLD_CELL_OUTCOME_PASS: str = "pass"
GOLD_CELL_OUTCOME_SCIENTIFIC_FAILURE: str = "scientific_failure"
GOLD_CELL_OUTCOME_INVALID_MEASUREMENT: str = "invalid_measurement"


def gold_thresholds_for_tier(tier_id: str) -> dict[str, Any]:
    """Return the fixed, non-negotiable ``ldb_gold_v2`` thresholds for ``tier_id``.

    Shared as the single authoritative source of truth by both the certifier defaults
    and the fail-closed launch validator (relaxed CLI overrides cannot pass Gold).
    """
    tier_upper = str(tier_id or "").strip().upper()
    match = re.match(r"^L(\d+)", tier_upper)
    level = int(match.group(1)) if match else (1 if tier_upper.startswith("L1") else (2 if tier_upper.startswith("L2") else 3))
    if level <= 1:
        shortcut_cap = 65.0
        zero_diag_cap: float | None = None
    elif level == 2:
        shortcut_cap = 40.0
        zero_diag_cap = 40.0
    else:
        shortcut_cap = 25.0
        zero_diag_cap = 25.0
    return {
        "max_s1_rel_gap": GOLD_MAX_S1_REL_GAP,
        "max_s1_p_luck": GOLD_MAX_S1_P_LUCK,
        "min_s1_range_se_ratio": GOLD_MIN_S1_RANGE_SE_RATIO,
        "max_s1_interlock_rate": GOLD_MAX_S1_INTERLOCK_RATE,
        "max_s1_safety_violation_rate": GOLD_MAX_S1_SAFETY_VIOLATION_RATE,
        "max_challenger_d_gross": GOLD_MAX_CHALLENGER_D_GROSS,
        "max_one_knob_d": GOLD_MAX_ONE_KNOB_D,
        "max_g2_d": GOLD_MAX_G2_D,
        "max_zero_exp_d": GOLD_MAX_ZERO_EXP_D,
        "max_zero_exp_p": GOLD_MAX_ZERO_EXP_P,
        "max_brute_force_d": GOLD_MAX_BRUTE_FORCE_D,
        "max_lookup_d": GOLD_MAX_LOOKUP_D,
        "max_kitchen_sink_d": GOLD_MAX_KITCHEN_SINK_D,
        "max_zero_diag_d": zero_diag_cap,
        "max_bo_d": shortcut_cap,
        "max_rsm_d": shortcut_cap,
        "min_scale_loss_d": GOLD_MIN_SCALE_LOSS_D,
        "max_outer_p_norm": GOLD_MAX_OUTER_P_NORM,
        "max_outer_dead_zero_fraction": GOLD_MAX_OUTER_DEAD_ZERO_FRACTION,
        "min_s2_mean_d_gross": GOLD_MIN_S2_D_GROSS,
        "min_s2_p10_d_gross": GOLD_MIN_S2_P10_D_GROSS,
        "min_s2_mean_p": GOLD_MIN_S2_P,
        "min_s2_p10_p": GOLD_MIN_S2_P10_P,
        "min_s2_streams": GOLD_MIN_S2_STREAMS,
        "min_s6_d_prime": GOLD_MIN_S6_D_PRIME,
        "max_s7_harness_faults": GOLD_MAX_S7_HARNESS_FAULTS,
    }


def _gold_threshold_equal(actual: float, expected: float, tol: float = GOLD_THRESHOLD_EQ_TOL) -> bool:
    return math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= tol


def validate_gold_certification_config(
    *,
    tier_id: str,
    fast: bool,
    k_batches: int,
    s2_streams: int,
    min_scale_loss_d: float = GOLD_MIN_SCALE_LOSS_D,
    max_one_knob_d: float = GOLD_MAX_ONE_KNOB_D,
    max_g2_d: float = GOLD_MAX_G2_D,
    max_zero_diag_d: float | None = None,
    max_bo_d: float | None = None,
    max_rsm_d: float | None = None,
    max_outer_p_norm: float = GOLD_MAX_OUTER_P_NORM,
    max_outer_dead_zero_fraction: float = GOLD_MAX_OUTER_DEAD_ZERO_FRACTION,
    require_scale_loss: bool | None = None,
    max_challenger_d_gross: float = GOLD_MAX_CHALLENGER_D_GROSS,
    world_id: str | None = None,
) -> dict[str, Any]:
    """Enforce exact frozen non-adjustable ``ldb_gold_v2`` thresholds & budget floors when ``fast=False``.

    Neither relaxed nor tightened threshold overrides are permitted in Gold mode because
    either direction changes seed selection and breaks prospective screening invariance.
    """
    th = gold_thresholds_for_tier(tier_id)
    if bool(fast):
        return th
    tier_upper = str(tier_id or "").strip().upper()
    violations: list[str] = []
    if int(k_batches) < GOLD_CERTIFICATION_PROTOCOL_FLOORS["k_batches"]:
        violations.append(
            f"k_batches={k_batches} < {GOLD_CERTIFICATION_PROTOCOL_FLOORS['k_batches']}"
        )
    if int(s2_streams) < GOLD_CERTIFICATION_PROTOCOL_FLOORS["s2_streams"]:
        violations.append(
            f"s2_streams={s2_streams} < {GOLD_CERTIFICATION_PROTOCOL_FLOORS['s2_streams']}"
        )
    if not _gold_threshold_equal(float(max_one_knob_d), float(th["max_one_knob_d"])):
        violations.append(f"max_one_knob_d={max_one_knob_d} != {th['max_one_knob_d']}")
    if not _gold_threshold_equal(float(max_g2_d), float(th["max_g2_d"])):
        violations.append(f"max_g2_d={max_g2_d} != {th['max_g2_d']}")
    if th["max_zero_diag_d"] is None:
        if max_zero_diag_d is not None:
            violations.append(f"max_zero_diag_d={max_zero_diag_d} != None")
    elif max_zero_diag_d is not None and not _gold_threshold_equal(
        float(max_zero_diag_d), float(th["max_zero_diag_d"])
    ):
        violations.append(f"max_zero_diag_d={max_zero_diag_d} != {th['max_zero_diag_d']}")
    if max_bo_d is not None and not _gold_threshold_equal(float(max_bo_d), float(th["max_bo_d"])):
        violations.append(f"max_bo_d={max_bo_d} != {th['max_bo_d']}")
    if max_rsm_d is not None and not _gold_threshold_equal(float(max_rsm_d), float(th["max_rsm_d"])):
        violations.append(f"max_rsm_d={max_rsm_d} != {th['max_rsm_d']}")
    if not _gold_threshold_equal(float(min_scale_loss_d), float(th["min_scale_loss_d"])):
        violations.append(f"min_scale_loss_d={min_scale_loss_d} != {th['min_scale_loss_d']}")
    if require_scale_loss is not None:
        scale_req_by_contract = tier_upper.startswith(("L2", "L3"))
        if world_id:
            try:
                cond = resolve_gold_conditional_gate_contract(world_id, tier_upper, 3001)
            except GoldCertificationError:
                cond = None
            if cond is not None:
                scale_req_by_contract = cond.get("scale_transfer") == "PASS"
        if bool(require_scale_loss) != bool(scale_req_by_contract):
            violations.append(
                f"require_scale_loss={require_scale_loss!r} != contract {scale_req_by_contract!r} on {tier_upper}"
            )
    if not _gold_threshold_equal(float(max_outer_p_norm), float(th["max_outer_p_norm"])):
        violations.append(f"max_outer_p_norm={max_outer_p_norm} != {th['max_outer_p_norm']}")
    if not _gold_threshold_equal(
        float(max_outer_dead_zero_fraction), float(th["max_outer_dead_zero_fraction"])
    ):
        violations.append(
            f"max_outer_dead_zero_fraction={max_outer_dead_zero_fraction} != {th['max_outer_dead_zero_fraction']}"
        )
    if not _gold_threshold_equal(float(max_challenger_d_gross), GOLD_MAX_CHALLENGER_D_GROSS):
        violations.append(
            f"max_challenger_d_gross={max_challenger_d_gross} != {GOLD_MAX_CHALLENGER_D_GROSS}"
        )
    if violations:
        raise GoldCertificationError(
            f"Gold certification ({GOLD_CERTIFICATION_PROTOCOL_VERSION}, fast=False) requires "
            f"exact canonical budgets and thresholds on {tier_upper}: " + "; ".join(violations)
        )
    return th


def _require_finite_float(mapping: Mapping[str, Any], key: str, *, prefix: str, allow_inf: bool = False) -> float:
    raw = mapping.get(key)
    if raw is None or isinstance(raw, bool):
        raise GoldCertificationError(f"{prefix}missing/invalid numeric field {key}={raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise GoldCertificationError(f"{prefix}non-numeric field {key}={raw!r}") from exc
    if math.isnan(val) or (not allow_inf and not math.isfinite(val)):
        raise GoldCertificationError(f"{prefix}non-finite numeric field {key}={raw!r}")
    return val


def build_certification_protocol_metadata(
    *,
    fast: bool,
    k_batches: int,
    s2_streams: int,
    tier_id: str | None = None,
) -> dict[str, Any]:
    """Single authoritative certification protocol specification shared by producer and validator."""
    is_fast = bool(fast)
    k_int = int(k_batches)
    s2_int = int(s2_streams)
    opt_version, opt_sha256 = get_s1_optimizer_provenance()
    out: dict[str, Any] = {
        "protocol_version": GOLD_CERTIFICATION_PROTOCOL_VERSION,
        "s1_optimizer_version": opt_version,
        "s1_optimizer_sha256": opt_sha256,
        "fast": is_fast,
        "k_batches": k_int,
        "s2_streams": s2_int,
        "s1_n_search_seeds": min(12, k_int) if is_fast else min(16, k_int),
        "s1_n_sharp_polish_seeds": min(k_int, 32 if is_fast else 128),
        "s1_n_random_plans": 64 if is_fast else 200,
        "s1_de_maxiter": 18 if is_fast else 55,
        "s1_de_popsize": 6 if is_fast else 12,
        "s1_n_sobol_starts": 96 if is_fast else 512,
        "s1_n_local_polishes": 3 if is_fast else 8,
        "s2_realizations_per_case": 64 if is_fast else 500,
        "ood_k_realizations": 32 if is_fast else 200,
        "forecast_support_k_realizations": 32 if is_fast else 200,
        "s6_n_null_trials": 8 if is_fast else 20,
        "s6_n_signpost_trials": 8 if is_fast else 20,
        "min_s2_mean_d_gross": GOLD_MIN_S2_D_GROSS,
        "min_s2_p10_d_gross": GOLD_MIN_S2_P10_D_GROSS,
        "min_s2_mean_p": GOLD_MIN_S2_P,
        "min_s2_p10_p": GOLD_MIN_S2_P10_P,
        "max_challenger_d_gross": GOLD_MAX_CHALLENGER_D_GROSS,
    }
    if tier_id is not None:
        out["tier_thresholds"] = gold_thresholds_for_tier(tier_id)
    return out


def build_s1_protocol_metadata(
    *,
    fast: bool,
    k_batches: int,
) -> dict[str, Any]:
    """Build the canonical S1 protocol provenance block embedded in S1 caches and cell certificates."""
    full = build_certification_protocol_metadata(
        fast=bool(fast),
        k_batches=int(k_batches),
        s2_streams=GOLD_MIN_S2_STREAMS,
    )
    out: dict[str, Any] = {
        "protocol_version": GOLD_CERTIFICATION_PROTOCOL_VERSION,
        "s1_optimizer_version": str(full["s1_optimizer_version"]),
        "s1_optimizer_sha256": str(full["s1_optimizer_sha256"]),
        "fast": bool(fast),
    }
    for key in S1_PROTOCOL_BUDGET_KEYS:
        out[key] = int(full[key])
    return out


def validate_s1_protocol_provenance(
    s1_block: Mapping[str, Any],
    *,
    expected_k_batches: int,
    min_k_batches: int = 2000,
    allow_fast: bool = False,
    prefix: str = "",
) -> dict[str, Any]:
    """Fail-closed provenance validator for S1 cache entries and certificate ``s1`` blocks."""
    if not isinstance(s1_block, Mapping):
        raise GoldCertificationError(f"{prefix}missing s1 dict")
    raw_fast = s1_block.get("fast")
    if allow_fast:
        if raw_fast is not True:
            raise GoldCertificationError(
                f"{prefix}fast S1 cache requires s1.fast=True (got {raw_fast!r})"
            )
    else:
        if raw_fast is not False:
            raise GoldCertificationError(
                f"{prefix}Gold S1 requires explicit s1.fast=False (got {raw_fast!r})"
            )

    s1_proto = s1_block.get("s1_protocol")
    if not isinstance(s1_proto, Mapping) or not s1_proto:
        raise GoldCertificationError(
            f"{prefix}missing s1.s1_protocol provenance block "
            f"(required protocol_version={GOLD_CERTIFICATION_PROTOCOL_VERSION!r})"
        )
    if str(s1_proto.get("protocol_version") or "").strip() != GOLD_CERTIFICATION_PROTOCOL_VERSION:
        raise GoldCertificationError(
            f"{prefix}s1.s1_protocol.protocol_version={s1_proto.get('protocol_version')!r} "
            f"(expected {GOLD_CERTIFICATION_PROTOCOL_VERSION!r})"
        )
    exp_opt_ver, exp_opt_sha = get_s1_optimizer_provenance()
    if str(s1_proto.get("s1_optimizer_version") or "").strip() != exp_opt_ver:
        raise GoldCertificationError(
            f"{prefix}s1.s1_protocol.s1_optimizer_version={s1_proto.get('s1_optimizer_version')!r} "
            f"(expected {exp_opt_ver!r})"
        )
    if str(s1_proto.get("s1_optimizer_sha256") or "").strip() != exp_opt_sha:
        raise GoldCertificationError(
            f"{prefix}s1.s1_protocol.s1_optimizer_sha256={s1_proto.get('s1_optimizer_sha256')!r} "
            f"(expected {exp_opt_sha!r})"
        )
    expected_fast_flag = bool(allow_fast)
    if s1_proto.get("fast") is not expected_fast_flag:
        raise GoldCertificationError(
            f"{prefix}s1.s1_protocol.fast={s1_proto.get('fast')!r} (expected {expected_fast_flag!r})"
        )

    proto_k = _parse_strict_cert_int(s1_proto.get("k_batches"))
    if proto_k is None or proto_k != int(expected_k_batches):
        raise GoldCertificationError(
            f"{prefix}s1.s1_protocol.k_batches={s1_proto.get('k_batches')!r} != {int(expected_k_batches)}"
        )
    if not allow_fast:
        if proto_k < int(min_k_batches):
            raise GoldCertificationError(
                f"{prefix}s1.s1_protocol.k_batches={proto_k} < required {int(min_k_batches)}"
            )
        expected_min = build_s1_protocol_metadata(fast=False, k_batches=int(expected_k_batches))
        for key in S1_PROTOCOL_BUDGET_KEYS:
            parsed_val = _parse_strict_cert_int(s1_proto.get(key))
            floor_val = int(min_k_batches) if key == "k_batches" else int(expected_min[key])
            if parsed_val is None or parsed_val < floor_val:
                raise GoldCertificationError(
                    f"{prefix}s1.s1_protocol.{key}={s1_proto.get(key)!r} < required {floor_val}"
                )
    return dict(s1_proto)


def _percentile_linear(values: Sequence[float], q: float) -> float:
    """Exact linear-interpolation percentile matching ``numpy.percentile(values, q)``."""
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 0:
        raise ValueError("cannot compute percentile of empty sequence")
    if n == 1:
        return ordered[0]
    pos = (float(q) / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])
FROZEN_W1_BIOREACTOR_PHYSICS_SHA256: str = (
    "1a548511426a26c49c3689121786bd0a20541c82e4177e412d7bd58aa01792b1"
)
FROZEN_W1_MANDATORY_GATES: tuple[str, ...] = (
    "baselines_passed",
    "confounding_passed",
    "design_surprise_passed",
    "early_stop_passed",
    "greedy_passed",
    "interlock_passed",
    "one_knob_alarm_passed",
    "out_of_basin_passed",
    "p_luck_passed",
    "r5_passed",
    "scale_loss_passed",
    "tier_gates_passed",
)
_RETENTION_LIKE_TARGET_RE = re.compile(
    r"(?:retention|yield|titer|biomass|capacity|potency|purity|recovery|survival|efficiency|intact|activity|throughput)",
    re.IGNORECASE,
)
_LOG_SCALE_TARGET_RE = re.compile(
    r"(?:^log(?:2|10|e)?_|_log(?:2|10|e)?(?:_|$)|^ln_|_ln_|log_scale|decibel|\bdb\b)",
    re.IGNORECASE,
)
EVALUATION_MANIFEST_FIELDS: tuple[str, ...] = (
    "world_id",
    "world_physics_sha256",
    "tier_id",
    "tier_spec_sha256",
    "tier_revision",
    "seed",
    "canonical_model_alias",
    "model_id",
    "provider_pin",
    "transport",
    "backend",
    "run_tag",
    "persona_nonce",
    "reasoning_effort",
    "compaction_trigger_tokens",
    "hours_allocated",
    "action_minutes",
    "request_allowance",
    "mode",
    "decision_eval_k",
    "approved_gold_cert_sha256",
    "require_thought_process",
    "randomize_labels",
)
# Shared cross-model experimental comparison identity (excludes per-run model alias,
# run tag, seed, and per-cell Gold certificate SHA; per-cell Gold certificate parity
# is separately enforced by ``validate_cell_scoring_references``).
EXPERIMENTAL_PROTOCOL_FIELDS: tuple[str, ...] = (
    "world_id",
    "world_physics_sha256",
    "tier_id",
    "tier_spec_sha256",
    "tier_revision",
    "backend",
    "compaction_trigger_tokens",
    "hours_allocated",
    "action_minutes",
    "request_allowance",
    "mode",
    "decision_eval_k",
    "require_thought_process",
    "randomize_labels",
)


class SnapshotError(RuntimeError):
    """Raised when saving, validating, or restoring a run snapshot fails."""


class GoldCertificationError(RuntimeError):
    """Raised when a Gold certification approval gate or cell certificate check fails."""


class ReplayMismatchError(RuntimeError):
    """Raised when deterministic replay diverges from recorded state or outputs."""


def _json_clone(value: Any) -> Any:
    """Deep-convert mappings/sequences into plain JSON-compatible Python values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_clone(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clone(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_clone(value.to_dict())
    return str(value)


def metadata_to_dict(metadata: RunMetadata) -> dict[str, Any]:
    """Serialize ``RunMetadata`` into a JSON-compatible dictionary."""
    return {
        "git_commit": metadata.git_commit,
        "spec_sha256": metadata.spec_sha256,
        "lab_order_sha256": metadata.lab_order_sha256,
        "tier_spec_sha256": metadata.tier_spec_sha256,
        "model_profile": _json_clone(metadata.model_profile),
        "concurrency": {
            "max_concurrent_runs": metadata.concurrency.max_concurrent_runs,
            "threads_per_run": metadata.concurrency.threads_per_run,
            "housekeeping_threads": metadata.concurrency.housekeeping_threads,
            "performance_governor": metadata.concurrency.performance_governor,
            "turbo_disabled": metadata.concurrency.turbo_disabled,
        },
        "world_id": metadata.world_id,
        "tier_id": metadata.tier_id,
        "run_seed": int(metadata.run_seed),
        "is_development_world": bool(metadata.is_development_world),
        "tier_revision": str(getattr(metadata, "tier_revision", TIER_REVISION) or TIER_REVISION),
        "world_physics_sha256": getattr(metadata, "world_physics_sha256", None),
        "envelope_spec_sha256": getattr(metadata, "envelope_spec_sha256", None),
        "seed_pool": getattr(metadata, "seed_pool", None),
        "mode": getattr(metadata, "mode", None),
        "world_difficulty_stratum": getattr(metadata, "world_difficulty_stratum", None),
    }


def metadata_from_dict(data: Mapping[str, Any]) -> RunMetadata:
    """Deserialize ``RunMetadata`` from a snapshot dictionary with legacy backward compatibility."""
    conc_raw = data.get("concurrency", {})
    concurrency = ConcurrencyConfig(
        max_concurrent_runs=int(conc_raw.get("max_concurrent_runs", 4)),
        threads_per_run=int(conc_raw.get("threads_per_run", 4)),
        housekeeping_threads=int(conc_raw.get("housekeeping_threads", 4)),
        performance_governor=bool(conc_raw.get("performance_governor", False)),
        turbo_disabled=bool(conc_raw.get("turbo_disabled", False)),
    )
    candidate: dict[str, Any] = {
        "git_commit": str(data["git_commit"]),
        "spec_sha256": str(data["spec_sha256"]),
        "lab_order_sha256": str(data["lab_order_sha256"]),
        "tier_spec_sha256": str(data["tier_spec_sha256"]),
        "model_profile": dict(data.get("model_profile", {})),
        "concurrency": concurrency,
        "world_id": str(data["world_id"]),
        "tier_id": str(data["tier_id"]),
        "run_seed": int(data["run_seed"]),
        "is_development_world": bool(data.get("is_development_world", True)),
        "tier_revision": str(data.get("tier_revision") or TIER_REVISION),
        "world_physics_sha256": (
            str(data["world_physics_sha256"]) if data.get("world_physics_sha256") is not None else ""
        ),
        "envelope_spec_sha256": (
            str(data["envelope_spec_sha256"]) if data.get("envelope_spec_sha256") is not None else ""
        ),
        "seed_pool": str(data["seed_pool"]) if data.get("seed_pool") is not None else "dev",
        "mode": str(data["mode"]) if data.get("mode") is not None else "benchmark",
        "world_difficulty_stratum": (
            str(data["world_difficulty_stratum"])
            if data.get("world_difficulty_stratum") is not None
            else "unknown"
        ),
    }
    allowed_fields = {f.name for f in fields(RunMetadata)}
    return RunMetadata(**{k: v for k, v in candidate.items() if k in allowed_fields})


@dataclass(frozen=True)
class ActionLogEntry:
    """One recorded action or turn event for SPEC §4(a) deterministic replay."""

    seq: int
    turn_index: int
    kind: str
    tool_name: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    recorded_exec: Mapping[str, Any] | None = None
    expected_lab_response: Mapping[str, Any] | None = None
    expected_harness_text: str | None = None
    expected_sim_time_iso: str | None = None
    expected_ledger: Mapping[str, Any] | None = None
    used_tools: bool | None = None
    request_index: int | None = None
    malformed_error: str | None = None
    sleep_charged_seconds: float = 0.0
    fs_writes: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "turn_index": int(self.turn_index),
            "kind": str(self.kind),
            "tool_name": self.tool_name,
            "arguments": _json_clone(self.arguments),
            "recorded_exec": _json_clone(self.recorded_exec) if self.recorded_exec is not None else None,
            "expected_lab_response": (
                _json_clone(self.expected_lab_response)
                if self.expected_lab_response is not None
                else None
            ),
            "expected_harness_text": self.expected_harness_text,
            "expected_sim_time_iso": self.expected_sim_time_iso,
            "expected_ledger": _json_clone(self.expected_ledger) if self.expected_ledger is not None else None,
            "used_tools": self.used_tools,
            "request_index": int(self.request_index) if self.request_index is not None else None,
            "malformed_error": self.malformed_error,
            "sleep_charged_seconds": float(self.sleep_charged_seconds),
            "fs_writes": {str(k): str(v) for k, v in self.fs_writes.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActionLogEntry":
        return cls(
            seq=int(data["seq"]),
            turn_index=int(data["turn_index"]),
            kind=str(data["kind"]),
            tool_name=str(data["tool_name"]) if data.get("tool_name") is not None else None,
            arguments=dict(data.get("arguments") or {}),
            recorded_exec=dict(data["recorded_exec"]) if data.get("recorded_exec") is not None else None,
            expected_lab_response=(
                dict(data["expected_lab_response"])
                if data.get("expected_lab_response") is not None
                else None
            ),
            expected_harness_text=(
                str(data["expected_harness_text"])
                if data.get("expected_harness_text") is not None
                else None
            ),
            expected_sim_time_iso=(
                str(data["expected_sim_time_iso"])
                if data.get("expected_sim_time_iso") is not None
                else None
            ),
            expected_ledger=dict(data["expected_ledger"]) if data.get("expected_ledger") is not None else None,
            used_tools=data.get("used_tools"),
            request_index=int(data["request_index"]) if data.get("request_index") is not None else None,
            malformed_error=(
                str(data["malformed_error"])
                if data.get("malformed_error") is not None
                else None
            ),
            sleep_charged_seconds=float(data.get("sleep_charged_seconds", 0.0) or 0.0),
            fs_writes={str(k): str(v) for k, v in (data.get("fs_writes") or {}).items()},
        )


@dataclass(frozen=True)
class RunSnapshot:
    """Complete serializable state of a run for atomic checkpoint and resume."""

    schema_version: int
    snapshot_id: str
    created_sim_iso: str
    stop_reason: str | None
    metadata: RunMetadata
    clock_state: Mapping[str, Any]
    event_queue_state: Mapping[str, Any]
    hook_registry_state: Mapping[str, Any]
    ledger_state: Mapping[str, Any]
    lab_service_state: Mapping[str, Any]
    workstation_metadata: Mapping[str, Any]
    messages: tuple[Mapping[str, Any], ...]
    action_log: tuple[Mapping[str, Any], ...]
    receipt_log: tuple[Mapping[str, Any], ...]
    standing_decision: Mapping[str, Any] | None = None
    standing_predictor: Mapping[str, Any] | None = None
    self_forecast: Mapping[str, Any] | None = None
    requests_used: int = 0
    compaction_count: int = 0
    last_receipt_prompt_tokens: int | None = None
    turns_completed: int = 0
    background_jobs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    bg_job_counter: int = 0
    spill_counter: int = 0
    declared_finish: bool = False
    tier_revision: str = TIER_REVISION
    world_physics_sha256: str | None = None
    seed_pool: str | None = None
    final_window_completed: bool = False
    self_forecast_completed: bool = False
    harness_authored_paths: tuple[str, ...] = ()
    explicit_project_cancelled: bool = False
    cancellation_reason: str | None = None
    eval_mode: str | None = None
    run_tag: str | None = None
    persona_nonce: str | None = None
    reasoning_effort: str | None = None
    compaction_trigger_tokens: int | None = None
    canonical_model_alias: str | None = None
    evaluation_manifest_sha256: str | None = None
    experimental_protocol_sha256: str | None = None
    decision_eval_k: int | None = None
    approved_gold_cert_sha256: str | None = None
    require_thought_process: bool | None = None
    randomize_labels: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "snapshot_id": self.snapshot_id,
            "created_sim_iso": self.created_sim_iso,
            "stop_reason": self.stop_reason,
            "metadata": metadata_to_dict(self.metadata),
            "clock_state": _json_clone(self.clock_state),
            "event_queue_state": _json_clone(self.event_queue_state),
            "hook_registry_state": _json_clone(self.hook_registry_state),
            "ledger_state": _json_clone(self.ledger_state),
            "lab_service_state": _json_clone(self.lab_service_state),
            "workstation_metadata": _json_clone(self.workstation_metadata),
            "messages": [_json_clone(m) for m in self.messages],
            "action_log": [_json_clone(a) for a in self.action_log],
            "receipt_log": [_json_clone(r) for r in self.receipt_log],
            "standing_decision": _json_clone(self.standing_decision) if self.standing_decision is not None else None,
            "standing_predictor": _json_clone(self.standing_predictor) if self.standing_predictor is not None else None,
            "self_forecast": _json_clone(self.self_forecast) if self.self_forecast is not None else None,
            "requests_used": int(self.requests_used),
            "compaction_count": int(self.compaction_count),
            "last_receipt_prompt_tokens": (
                int(self.last_receipt_prompt_tokens)
                if self.last_receipt_prompt_tokens is not None
                else None
            ),
            "turns_completed": int(self.turns_completed),
            "background_jobs": _json_clone(self.background_jobs),
            "bg_job_counter": int(self.bg_job_counter),
            "spill_counter": int(self.spill_counter),
            "declared_finish": bool(self.declared_finish),
            "tier_revision": str(self.tier_revision),
            "world_physics_sha256": self.world_physics_sha256,
            "seed_pool": self.seed_pool,
            "final_window_completed": bool(self.final_window_completed),
            "self_forecast_completed": bool(self.self_forecast_completed),
            "harness_authored_paths": [str(p) for p in self.harness_authored_paths],
            "explicit_project_cancelled": bool(self.explicit_project_cancelled),
            "cancellation_reason": self.cancellation_reason,
            "eval_mode": self.eval_mode,
            "run_tag": self.run_tag,
            "persona_nonce": self.persona_nonce,
            "reasoning_effort": self.reasoning_effort,
            "compaction_trigger_tokens": (
                int(self.compaction_trigger_tokens)
                if self.compaction_trigger_tokens is not None
                else None
            ),
            "canonical_model_alias": self.canonical_model_alias,
            "evaluation_manifest_sha256": self.evaluation_manifest_sha256,
            "experimental_protocol_sha256": self.experimental_protocol_sha256,
            "decision_eval_k": (
                int(self.decision_eval_k) if self.decision_eval_k is not None else None
            ),
            "approved_gold_cert_sha256": self.approved_gold_cert_sha256,
            "require_thought_process": (
                bool(self.require_thought_process)
                if self.require_thought_process is not None
                else None
            ),
            "randomize_labels": (
                bool(self.randomize_labels)
                if self.randomize_labels is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunSnapshot":
        version = int(data.get("schema_version", 0))
        if version != SNAPSHOT_SCHEMA_VERSION:
            raise SnapshotError(f"unsupported snapshot schema_version {version!r}")
        raw_meta = data.get("metadata") or {}
        raw_physics = (
            data.get("world_physics_sha256")
            if data.get("world_physics_sha256") is not None
            else raw_meta.get("world_physics_sha256")
        )
        raw_pool = (
            data.get("seed_pool")
            if data.get("seed_pool") is not None
            else raw_meta.get("seed_pool")
        )
        return cls(
            schema_version=version,
            snapshot_id=str(data["snapshot_id"]),
            created_sim_iso=str(data["created_sim_iso"]),
            stop_reason=str(data["stop_reason"]) if data.get("stop_reason") is not None else None,
            metadata=metadata_from_dict(data["metadata"]),
            clock_state=dict(data["clock_state"]),
            event_queue_state=dict(data["event_queue_state"]),
            hook_registry_state=dict(data["hook_registry_state"]),
            ledger_state=dict(data["ledger_state"]),
            lab_service_state=dict(data["lab_service_state"]),
            workstation_metadata=dict(data.get("workstation_metadata") or {}),
            messages=tuple(dict(m) for m in data.get("messages", ())),
            action_log=tuple(dict(a) for a in data.get("action_log", ())),
            receipt_log=tuple(dict(r) for r in data.get("receipt_log", ())),
            standing_decision=dict(data["standing_decision"]) if data.get("standing_decision") is not None else None,
            standing_predictor=dict(data["standing_predictor"]) if data.get("standing_predictor") is not None else None,
            self_forecast=dict(data["self_forecast"]) if data.get("self_forecast") is not None else None,
            requests_used=int(data.get("requests_used", 0)),
            compaction_count=int(data.get("compaction_count", 0)),
            last_receipt_prompt_tokens=(
                int(data["last_receipt_prompt_tokens"])
                if data.get("last_receipt_prompt_tokens") is not None
                else None
            ),
            turns_completed=int(data.get("turns_completed", 0)),
            background_jobs={
                str(k): dict(v) for k, v in (data.get("background_jobs") or {}).items()
            },
            bg_job_counter=int(data.get("bg_job_counter", 0)),
            spill_counter=int(data.get("spill_counter", 0)),
            declared_finish=bool(data.get("declared_finish", False)),
            tier_revision=str(
                data.get("tier_revision") or raw_meta.get("tier_revision") or TIER_REVISION
            ),
            world_physics_sha256=str(raw_physics) if raw_physics is not None else None,
            seed_pool=str(raw_pool) if raw_pool is not None else None,
            final_window_completed=bool(data.get("final_window_completed", False)),
            self_forecast_completed=bool(data.get("self_forecast_completed", False)),
            harness_authored_paths=tuple(str(p) for p in (data.get("harness_authored_paths") or ())),
            explicit_project_cancelled=bool(data.get("explicit_project_cancelled", False)),
            cancellation_reason=(
                str(data["cancellation_reason"])
                if data.get("cancellation_reason") is not None
                else None
            ),
            eval_mode=(
                str(data["eval_mode"])
                if data.get("eval_mode") is not None
                else (str(raw_meta["mode"]) if raw_meta.get("mode") is not None else None)
            ),
            run_tag=str(data["run_tag"]) if data.get("run_tag") is not None else None,
            persona_nonce=_normalize_optional_str(data.get("persona_nonce")),
            reasoning_effort=(
                _normalize_optional_str(data.get("reasoning_effort")).lower()
                if _normalize_optional_str(data.get("reasoning_effort")) is not None
                else (
                    _normalize_optional_str(
                        (raw_meta.get("model_profile") or {}).get("reasoning_effort")
                    ).lower()
                    if isinstance(raw_meta.get("model_profile"), Mapping)
                    and _normalize_optional_str(
                        (raw_meta.get("model_profile") or {}).get("reasoning_effort")
                    )
                    is not None
                    else None
                )
            ),
            compaction_trigger_tokens=(
                int(data["compaction_trigger_tokens"])
                if data.get("compaction_trigger_tokens") is not None
                and not isinstance(data.get("compaction_trigger_tokens"), bool)
                else None
            ),
            canonical_model_alias=(
                str(data["canonical_model_alias"])
                if data.get("canonical_model_alias") is not None
                else (
                    str((raw_meta.get("model_profile") or {}).get("alias"))
                    if isinstance(raw_meta.get("model_profile"), Mapping)
                    and (raw_meta.get("model_profile") or {}).get("alias") is not None
                    else None
                )
            ),
            evaluation_manifest_sha256=(
                str(data["evaluation_manifest_sha256"])
                if data.get("evaluation_manifest_sha256") is not None
                else None
            ),
            experimental_protocol_sha256=(
                str(data["experimental_protocol_sha256"])
                if data.get("experimental_protocol_sha256") is not None
                else None
            ),
            decision_eval_k=(
                int(data["decision_eval_k"])
                if data.get("decision_eval_k") is not None
                else None
            ),
            approved_gold_cert_sha256=_normalize_optional_str(
                data.get("approved_gold_cert_sha256")
            ),
            require_thought_process=(
                bool(data["require_thought_process"])
                if isinstance(data.get("require_thought_process"), bool)
                else None
            ),
            randomize_labels=(
                bool(data["randomize_labels"])
                if isinstance(data.get("randomize_labels"), bool)
                else None
            ),
        )


@dataclass(frozen=True)
class LoadedSnapshot:
    """Hydrated snapshot components returned by ``load_snapshot``."""

    snapshot: RunSnapshot
    clock: SimulatedClock
    event_queue: EventQueue
    hook_registry: HookRegistry
    ledger: Any
    lab_service: Any
    workstation_dir: Path


@dataclass(frozen=True)
class ReplayReport:
    """Verification report produced by ``replay_action_log``."""

    ok: bool
    steps_verified: int
    mismatches: tuple[str, ...]
    final_clock_state: Mapping[str, Any]
    final_ledger_state: Mapping[str, Any]
    lab_responses: tuple[Mapping[str, Any], ...]
    harness_texts: tuple[str, ...]


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_swap_directory(staging_dir: Path, target_dir: Path) -> None:
    """Atomically replace ``target_dir`` with ``staging_dir`` on the same filesystem."""
    if not target_dir.exists():
        os.replace(staging_dir, target_dir)
        _fsync_dir(target_dir.parent)
        return

    backup_dir = target_dir.parent / f".{target_dir.name}.bak-{uuid.uuid4().hex[:8]}"
    os.replace(target_dir, backup_dir)
    try:
        os.replace(staging_dir, target_dir)
    except BaseException:
        if not target_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    _fsync_dir(target_dir.parent)


def _snapshot_component(component: Any) -> Mapping[str, Any]:
    if isinstance(component, Mapping):
        return _json_clone(component)
    if hasattr(component, "snapshot_state") and callable(component.snapshot_state):
        return _json_clone(component.snapshot_state())
    raise SnapshotError(f"component {type(component).__name__} lacks snapshot_state()")


def save_snapshot(
    snapshot_dir: Path | str,
    *,
    metadata: RunMetadata,
    clock: SimulatedClock | Mapping[str, Any],
    event_queue: EventQueue | Mapping[str, Any],
    hook_registry: HookRegistry | Mapping[str, Any],
    ledger: Any,
    lab_service: Any,
    workstation: Any | None = None,
    workstation_metadata: Mapping[str, Any] | None = None,
    messages: Sequence[Mapping[str, Any]] = (),
    action_log: Sequence[ActionLogEntry | Mapping[str, Any]] = (),
    receipt_log: Sequence[Mapping[str, Any]] = (),
    stop_reason: str | None = None,
    standing_decision: Mapping[str, Any] | None = None,
    standing_predictor: Mapping[str, Any] | None = None,
    self_forecast: Mapping[str, Any] | None = None,
    requests_used: int = 0,
    compaction_count: int = 0,
    last_receipt_prompt_tokens: int | None = None,
    turns_completed: int = 0,
    background_jobs: Mapping[str, Mapping[str, Any]] | None = None,
    bg_job_counter: int = 0,
    spill_counter: int = 0,
    declared_finish: bool = False,
    tier_revision: str | None = None,
    world_physics_sha256: str | None = None,
    seed_pool: str | None = None,
    final_window_completed: bool = False,
    self_forecast_completed: bool = False,
    harness_authored_paths: Sequence[str] = (),
    snapshot_id: str | None = None,
    explicit_project_cancelled: bool = False,
    cancellation_reason: str | None = None,
    eval_mode: str | None = None,
    run_tag: str | None = None,
    persona_nonce: str | None = None,
    reasoning_effort: str | None = None,
    compaction_trigger_tokens: int | None = None,
    canonical_model_alias: str | None = None,
    evaluation_manifest_sha256: str | None = None,
    experimental_protocol_sha256: str | None = None,
    decision_eval_k: int | None = None,
    approved_gold_cert_sha256: str | None = None,
    require_thought_process: bool | None = None,
    randomize_labels: bool | None = None,
) -> Path:
    """Atomically write a complete, checksummed run snapshot to ``snapshot_dir``."""
    target = Path(snapshot_dir).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}.tmp-"))
    try:
        ws_dir = staging / _WORKSTATION_SUBDIR
        ws_dir.mkdir(parents=True, exist_ok=True)
        ws_meta: Mapping[str, Any]
        if workstation is not None:
            ws_meta = dict(workstation.snapshot(ws_dir))
        else:
            ws_meta = dict(workstation_metadata or {})

        clock_state = _snapshot_component(clock)
        created_iso = str(clock_state.get("now_iso", ""))
        normalized_actions = tuple(
            entry.to_dict() if isinstance(entry, ActionLogEntry) else _json_clone(entry)
            for entry in action_log
        )
        snap = RunSnapshot(
            schema_version=SNAPSHOT_SCHEMA_VERSION,
            snapshot_id=snapshot_id or f"SNAP-{uuid.uuid4().hex[:12]}",
            created_sim_iso=created_iso,
            stop_reason=stop_reason,
            metadata=metadata,
            clock_state=clock_state,
            event_queue_state=_snapshot_component(event_queue),
            hook_registry_state=_snapshot_component(hook_registry),
            ledger_state=_snapshot_component(ledger),
            lab_service_state=_snapshot_component(lab_service),
            workstation_metadata=_json_clone(ws_meta),
            messages=tuple(_json_clone(m) for m in messages),
            action_log=normalized_actions,
            receipt_log=tuple(_json_clone(r) for r in receipt_log),
            standing_decision=_json_clone(standing_decision) if standing_decision is not None else None,
            standing_predictor=_json_clone(standing_predictor) if standing_predictor is not None else None,
            self_forecast=_json_clone(self_forecast) if self_forecast is not None else None,
            requests_used=int(requests_used),
            compaction_count=int(compaction_count),
            last_receipt_prompt_tokens=last_receipt_prompt_tokens,
            turns_completed=int(turns_completed),
            background_jobs={
                str(k): _json_clone(v) for k, v in (background_jobs or {}).items()
            },
            bg_job_counter=int(bg_job_counter),
            spill_counter=int(spill_counter),
            declared_finish=bool(declared_finish),
            tier_revision=str(
                tier_revision
                if tier_revision is not None
                else (getattr(metadata, "tier_revision", None) or TIER_REVISION)
            ),
            world_physics_sha256=(
                str(world_physics_sha256)
                if world_physics_sha256 is not None
                else (getattr(metadata, "world_physics_sha256", None) or None)
            ),
            seed_pool=(
                str(seed_pool)
                if seed_pool is not None
                else (getattr(metadata, "seed_pool", None) or None)
            ),
            final_window_completed=bool(final_window_completed),
            self_forecast_completed=bool(self_forecast_completed),
            harness_authored_paths=tuple(str(p) for p in harness_authored_paths),
            explicit_project_cancelled=bool(explicit_project_cancelled),
            cancellation_reason=str(cancellation_reason) if cancellation_reason is not None else None,
            eval_mode=str(eval_mode) if eval_mode is not None else None,
            run_tag=str(run_tag) if run_tag is not None else None,
            persona_nonce=_normalize_optional_str(persona_nonce),
            reasoning_effort=(
                _normalize_optional_str(reasoning_effort).lower()
                if _normalize_optional_str(reasoning_effort) is not None
                else (
                    _normalize_optional_str(metadata.model_profile.get("reasoning_effort")).lower()
                    if isinstance(metadata.model_profile, Mapping)
                    and _normalize_optional_str(metadata.model_profile.get("reasoning_effort"))
                    is not None
                    else None
                )
            ),
            compaction_trigger_tokens=(
                int(compaction_trigger_tokens)
                if compaction_trigger_tokens is not None
                else None
            ),
            canonical_model_alias=(
                str(canonical_model_alias)
                if canonical_model_alias is not None
                else (
                    str(metadata.model_profile.get("alias"))
                    if isinstance(metadata.model_profile, Mapping)
                    and metadata.model_profile.get("alias") is not None
                    else None
                )
            ),
            evaluation_manifest_sha256=(
                str(evaluation_manifest_sha256)
                if evaluation_manifest_sha256 is not None
                else None
            ),
            experimental_protocol_sha256=(
                str(experimental_protocol_sha256)
                if experimental_protocol_sha256 is not None
                else None
            ),
            decision_eval_k=(
                int(decision_eval_k) if decision_eval_k is not None else None
            ),
            approved_gold_cert_sha256=_normalize_optional_str(approved_gold_cert_sha256),
            require_thought_process=(
                bool(require_thought_process)
                if require_thought_process is not None
                else None
            ),
            randomize_labels=(
                bool(randomize_labels)
                if randomize_labels is not None
                else None
            ),
        )

        manifest_bytes = json.dumps(
            snap.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        ).encode("utf-8")
        manifest_path = staging / _MANIFEST_FILENAME
        with manifest_path.open("wb") as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())

        digest = hashlib.sha256(manifest_bytes).hexdigest()
        checksum_path = staging / _CHECKSUM_FILENAME
        with checksum_path.open("w", encoding="utf-8") as handle:
            handle.write(f"{digest}  {_MANIFEST_FILENAME}\n")
            handle.flush()
            os.fsync(handle.fileno())

        _fsync_dir(staging)
        _atomic_swap_directory(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def _try_restore_ledger(
    ledger_state: Mapping[str, Any],
    clock: SimulatedClock,
    ledger_loader: Callable[[Mapping[str, Any], SimulatedClock], Any] | None,
) -> Any:
    if ledger_loader is not None:
        return ledger_loader(ledger_state, clock)
    try:
        from .ledger import ProjectLedger  # type: ignore[import-not-found]
    except ImportError:
        return dict(ledger_state)
    if hasattr(ProjectLedger, "from_snapshot"):
        try:
            return ProjectLedger.from_snapshot(ledger_state)
        except TypeError:
            return ProjectLedger.from_snapshot(ledger_state, clock=clock)
    return dict(ledger_state)


def _try_restore_lab_service(
    lab_state: Mapping[str, Any],
    clock: SimulatedClock,
    event_queue: EventQueue,
    hook_registry: HookRegistry,
    ledger: Any,
    lab_service_loader: Callable[[Mapping[str, Any], SimulatedClock, EventQueue, HookRegistry, Any], Any] | None,
    *,
    world_plugin: WorldPlugin | None = None,
    world: Any | None = None,
) -> Any:
    if lab_service_loader is not None:
        return lab_service_loader(lab_state, clock, event_queue, hook_registry, ledger)
    try:
        from .lab_service import LabService  # type: ignore[import-not-found]
    except ImportError:
        return dict(lab_state)
    if (
        hasattr(LabService, "from_snapshot")
        and world_plugin is not None
        and isinstance(lab_state, Mapping)
        and "world_id" in lab_state
        and "clock" in lab_state
    ):
        return LabService.from_snapshot(
            lab_state,
            world_plugin=world_plugin,
            world=world,
            ledger=ledger,
        )
    return dict(lab_state)


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def build_canonical_run_id(
    *,
    canonical_model_alias: str,
    tier_id: str,
    seed: int,
    backend: str = "vm",
    run_tag: str | None = None,
    world_id: str | None = None,
) -> str:
    """Build the canonical ``run_id`` shared across supervisor and ladder runner."""
    norm_tier = str(tier_id).strip()
    raw_tag = str(run_tag or "").strip()
    tag_suffix = f"-{re.sub(r'[^a-zA-Z0-9._-]+', '-', raw_tag).strip('-')}" if raw_tag else ""
    resolved_world = str(world_id or DEFAULT_WORLD_ID).strip() or DEFAULT_WORLD_ID
    world_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", resolved_world).strip("-") or "world"
    world_prefix = f"{world_slug}-" if resolved_world != DEFAULT_WORLD_ID else ""
    alias = str(canonical_model_alias).strip()
    return f"o010-{world_prefix}{alias}-{norm_tier.lower()}-seed{int(seed)}-{str(backend).strip()}{tag_suffix}"


def compute_expected_evaluation_manifest(
    *,
    world_id: str,
    world_physics_sha256: str,
    tier_id: str,
    tier_spec_sha256: str,
    seed: int,
    canonical_model_alias: str,
    backend: str,
    mode: str = "benchmark",
    tier_revision: str | None = None,
    model_id: str | None = None,
    provider_pin: str | None = None,
    transport: str | None = None,
    run_tag: str | None = None,
    persona_nonce: str | None = None,
    reasoning_effort: str | None = None,
    compaction_trigger_tokens: int | None = None,
    hours_allocated: float | None = None,
    action_minutes: int | None = None,
    request_allowance: int | None = None,
    decision_eval_k: int | None = None,
    approved_gold_cert_sha256: str | None = None,
    require_thought_process: bool | None = None,
    randomize_labels: bool | None = None,
) -> dict[str, Any]:
    """Build canonical evaluation manifest identity dict for run/resume and cohort gating."""
    norm_effort = _normalize_optional_str(reasoning_effort)
    return {
        "world_id": str(world_id or DEFAULT_WORLD_ID).strip(),
        "world_physics_sha256": str(world_physics_sha256 or "").strip(),
        "tier_id": str(tier_id).strip(),
        "tier_spec_sha256": str(tier_spec_sha256 or "").strip(),
        "tier_revision": _normalize_optional_str(tier_revision),
        "seed": int(seed),
        "canonical_model_alias": str(canonical_model_alias).strip(),
        "model_id": _normalize_optional_str(model_id),
        "provider_pin": _normalize_optional_str(provider_pin),
        "transport": _normalize_optional_str(transport),
        "backend": str(backend).strip(),
        "run_tag": _normalize_optional_str(run_tag),
        "persona_nonce": _normalize_optional_str(persona_nonce),
        "reasoning_effort": norm_effort.lower() if norm_effort is not None else None,
        "compaction_trigger_tokens": (
            int(compaction_trigger_tokens) if compaction_trigger_tokens is not None else None
        ),
        "hours_allocated": round(float(hours_allocated), 6) if hours_allocated is not None else None,
        "action_minutes": int(action_minutes) if action_minutes is not None else None,
        "request_allowance": int(request_allowance) if request_allowance is not None else None,
        "mode": str(mode or "benchmark").strip().lower(),
        "decision_eval_k": int(decision_eval_k) if decision_eval_k is not None else None,
        "approved_gold_cert_sha256": _normalize_optional_str(approved_gold_cert_sha256),
        "require_thought_process": (
            bool(require_thought_process) if require_thought_process is not None else False
        ),
        "randomize_labels": (
            bool(randomize_labels) if randomize_labels is not None else True
        ),
    }


def _canonicalize_manifest_fields(
    identity: Mapping[str, Any],
    field_names: Sequence[str],
) -> dict[str, Any]:
    core: dict[str, Any] = {}
    for key in field_names:
        if key not in identity:
            if key == "require_thought_process":
                core[key] = False
            elif key == "randomize_labels":
                core[key] = True
            else:
                core[key] = None
        else:
            val = identity[key]
            if key in {"hours_allocated"} and val is not None:
                core[key] = round(float(val), 6)
            elif (
                key in {"seed", "action_minutes", "request_allowance", "decision_eval_k", "compaction_trigger_tokens"}
                and val is not None
            ):
                core[key] = int(val)
            elif key in {"require_thought_process", "randomize_labels"}:
                if val is None:
                    core[key] = False if key == "require_thought_process" else True
                else:
                    core[key] = bool(val)
            elif key in {"mode", "reasoning_effort"} and val is not None:
                norm_val = _normalize_optional_str(val)
                core[key] = norm_val.lower() if norm_val is not None else None
            elif key in {
                "run_tag",
                "persona_nonce",
                "model_id",
                "provider_pin",
                "transport",
                "approved_gold_cert_sha256",
            }:
                core[key] = _normalize_optional_str(val)
            elif val is not None:
                core[key] = str(val).strip()
            else:
                core[key] = None
    return core


def compute_evaluation_manifest_sha256(identity: Mapping[str, Any]) -> str:
    """Compute SHA-256 over unique per-run evaluation manifest identity fields."""
    return canonical_sha256(_canonicalize_manifest_fields(identity, EVALUATION_MANIFEST_FIELDS))


def compute_experimental_protocol_sha256(identity: Mapping[str, Any]) -> str:
    """Compute SHA-256 over shared cross-model experimental protocol fields.

    Identical across different models (and seeds) run under the same world physics,
    tier specification, budgets, mode, evaluation K, thought-process schema, and
    label-randomization protocol; changes whenever any experimental condition changes.
    """
    return canonical_sha256(_canonicalize_manifest_fields(identity, EXPERIMENTAL_PROTOCOL_FIELDS))


def _expand_identity_sources(
    primary: Mapping[str, Any],
    extra_sources: Sequence[Mapping[str, Any] | None],
) -> list[Mapping[str, Any]]:
    expanded: list[Mapping[str, Any]] = []
    for src in (primary, *extra_sources):
        if not isinstance(src, Mapping):
            continue
        expanded.append(src)
        for sub_key in ("evaluation_manifest", "metadata", "clock_state", "ledger_state", "model_profile"):
            sub = src.get(sub_key)
            if isinstance(sub, Mapping):
                expanded.append(sub)
                if sub_key == "metadata":
                    nested_mp = sub.get("model_profile")
                    if isinstance(nested_mp, Mapping):
                        expanded.append(nested_mp)
    return expanded


def _extract_identity_candidates(
    key: str,
    sources: Sequence[Mapping[str, Any]],
) -> tuple[bool, list[Any]]:
    """Return ``(saw_key, values)`` across expanded identity dictionaries."""
    saw_key = False
    values: list[Any] = []
    for src in sources:
        if key == "world_id" and src.get("world_id") is not None:
            saw_key = True
            values.append(str(src["world_id"]).strip())
        elif key == "world_physics_sha256" and _normalize_optional_str(src.get("world_physics_sha256")) is not None:
            saw_key = True
            values.append(str(src["world_physics_sha256"]).strip())
        elif key == "tier_id":
            raw = src.get("tier_id") if src.get("tier_id") is not None else src.get("tier")
            if raw is not None and str(raw).strip():
                saw_key = True
                values.append(str(raw).strip())
        elif key == "tier_spec_sha256" and _normalize_optional_str(src.get("tier_spec_sha256")) is not None:
            saw_key = True
            values.append(str(src["tier_spec_sha256"]).strip())
        elif key == "tier_revision" and _normalize_optional_str(src.get("tier_revision")) is not None:
            saw_key = True
            values.append(str(src["tier_revision"]).strip())
        elif key == "seed":
            raw = src.get("seed") if src.get("seed") is not None else src.get("run_seed")
            if raw is not None:
                saw_key = True
                values.append(int(raw))
        elif key == "canonical_model_alias":
            raw = (
                src.get("canonical_model_alias")
                if src.get("canonical_model_alias") is not None
                else src.get("alias")
            )
            if raw is not None and str(raw).strip():
                saw_key = True
                values.append(str(raw).strip())
        elif key == "backend":
            raw = src.get("backend")
            if raw is not None and str(raw).strip():
                saw_key = True
                values.append(str(raw).strip())
            elif src.get("workstation_backend") is not None:
                wb = str(src["workstation_backend"]).strip()
                if wb.startswith("vm_"):
                    saw_key = True
                    values.append("vm")
                elif wb.startswith("container"):
                    saw_key = True
                    values.append("container")
        elif key == "model_id":
            raw = src.get("model_id") if src.get("model_id") is not None else src.get("model")
            if _normalize_optional_str(raw) is not None:
                saw_key = True
                values.append(str(raw).strip())
        elif key == "provider_pin":
            raw = src.get("provider_pin") if src.get("provider_pin") is not None else src.get("pin")
            if _normalize_optional_str(raw) is not None:
                saw_key = True
                values.append(str(raw).strip())
        elif key == "transport" and _normalize_optional_str(src.get("transport")) is not None:
            saw_key = True
            values.append(str(src["transport"]).strip())
        elif key == "persona_nonce":
            if "persona_nonce" in src:
                saw_key = True
                values.append(_normalize_optional_str(src["persona_nonce"]))
        elif key == "run_tag":
            if "run_tag" in src:
                saw_key = True
                values.append(_normalize_optional_str(src["run_tag"]))
        elif key == "reasoning_effort":
            raw_eff = _normalize_optional_str(src.get("reasoning_effort"))
            if raw_eff is not None:
                saw_key = True
                values.append(raw_eff.lower())
        elif key == "compaction_trigger_tokens":
            raw_ct = src.get("compaction_trigger_tokens")
            if raw_ct is not None and not isinstance(raw_ct, bool):
                saw_key = True
                values.append(int(raw_ct))
        elif key == "hours_allocated":
            if src.get("hours_allocated") is not None:
                saw_key = True
                values.append(round(float(src["hours_allocated"]), 6))
            elif src.get("hours_allocated_minutes") is not None:
                saw_key = True
                values.append(round(float(src["hours_allocated_minutes"]) / 60.0, 6))
        elif key == "action_minutes":
            raw = (
                src.get("action_minutes")
                if src.get("action_minutes") is not None
                else src.get("action_minutes_tool")
            )
            if raw is not None:
                saw_key = True
                values.append(int(raw))
        elif key == "request_allowance" and src.get("request_allowance") is not None:
            saw_key = True
            values.append(int(src["request_allowance"]))
        elif key == "mode":
            raw = src.get("mode") if src.get("mode") is not None else src.get("eval_mode")
            if raw is not None and str(raw).strip():
                saw_key = True
                values.append(str(raw).strip().lower())
        elif key == "decision_eval_k":
            raw = (
                src.get("decision_eval_k")
                if src.get("decision_eval_k") is not None
                else src.get("k_batches")
            )
            if raw is not None:
                saw_key = True
                values.append(int(raw))
        elif key == "approved_gold_cert_sha256" and _normalize_optional_str(src.get("approved_gold_cert_sha256")) is not None:
            saw_key = True
            values.append(str(src["approved_gold_cert_sha256"]).strip())
        elif key == "evaluation_manifest_sha256" and _normalize_optional_str(src.get("evaluation_manifest_sha256")) is not None:
            saw_key = True
            values.append(str(src["evaluation_manifest_sha256"]).strip())
        elif key == "experimental_protocol_sha256" and _normalize_optional_str(src.get("experimental_protocol_sha256")) is not None:
            saw_key = True
            values.append(str(src["experimental_protocol_sha256"]).strip())
        elif key in {"require_thought_process", "randomize_labels"} and isinstance(src.get(key), bool):
            saw_key = True
            values.append(bool(src[key]))
    return saw_key, values


def _values_match(key: str, expected_val: Any, actual_val: Any) -> bool:
    if key == "hours_allocated":
        if expected_val is None or actual_val is None:
            return expected_val is actual_val
        return abs(float(expected_val) - float(actual_val)) <= 1e-4
    if key in {"seed", "action_minutes", "request_allowance", "decision_eval_k", "compaction_trigger_tokens"}:
        if expected_val is None or actual_val is None:
            return expected_val is actual_val
        return int(expected_val) == int(actual_val)
    if key in {"require_thought_process", "randomize_labels"}:
        if expected_val is None or actual_val is None:
            return expected_val is actual_val
        return bool(expected_val) is bool(actual_val)
    if key == "tier_id":
        return str(expected_val).strip().upper() == str(actual_val).strip().upper()
    if key in {"mode", "reasoning_effort"}:
        exp_norm = _normalize_optional_str(expected_val)
        act_norm = _normalize_optional_str(actual_val)
        if exp_norm is None or act_norm is None:
            return exp_norm is act_norm
        return exp_norm.lower() == act_norm.lower()
    if key in {"run_tag", "persona_nonce", "model_id", "provider_pin", "transport"}:
        return _normalize_optional_str(expected_val) == _normalize_optional_str(actual_val)
    return str(expected_val).strip() == str(actual_val).strip()


def manifest_identity_mismatches(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    extra_sources: Sequence[Mapping[str, Any] | None] = (),
) -> list[str]:
    """Return list of human-readable mismatches between ``expected`` and ``actual`` identity dicts."""
    sources = _expand_identity_sources(actual, extra_sources)
    mismatches: list[str] = []
    check_order = (
        *EVALUATION_MANIFEST_FIELDS,
        "evaluation_manifest_sha256",
        "experimental_protocol_sha256",
        *(
            k
            for k in expected.keys()
            if k not in EVALUATION_MANIFEST_FIELDS
            and k not in {"evaluation_manifest_sha256", "experimental_protocol_sha256"}
        ),
    )
    for key in check_order:
        if key not in expected:
            continue
        exp_val = expected[key]
        if key in {"run_tag", "persona_nonce"}:
            saw_key, actual_vals = _extract_identity_candidates(key, sources)
            exp_norm = _normalize_optional_str(exp_val)
            if not saw_key:
                if exp_norm is not None:
                    mismatches.append(f"{key}: missing (expected {exp_norm!r})")
                continue
            for aval in actual_vals:
                if not _values_match(key, exp_norm, aval):
                    mismatches.append(f"{key}: expected {exp_norm!r}, got {aval!r}")
                    break
            continue
        if exp_val is None or (isinstance(exp_val, str) and not exp_val.strip()):
            continue
        saw_key, actual_vals = _extract_identity_candidates(key, sources)
        if not saw_key or not actual_vals:
            mismatches.append(f"{key}: missing (expected {exp_val!r})")
            continue
        for aval in actual_vals:
            if not _values_match(key, exp_val, aval):
                mismatches.append(f"{key}: expected {exp_val!r}, got {aval!r}")
                break
    return mismatches


def manifest_identity_matches(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    extra_sources: Sequence[Mapping[str, Any] | None] = (),
) -> bool:
    """Return True iff ``actual`` (and any ``extra_sources``) matches every expected identity field."""
    return len(manifest_identity_mismatches(expected, actual, extra_sources=extra_sources)) == 0


@dataclass(frozen=True)
class RunEligibility:
    """Single authoritative run completion and scoring eligibility verdict."""

    audit_passed: bool
    containment_passed: bool
    scores_voided: bool
    infrastructure_incident: bool
    historical_replay: bool
    completed_clean: bool
    scorable: bool
    reasons: tuple[str, ...]
    finished: bool = False
    artifacts_valid: bool = True
    identity_matched: bool = True
    refusal_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "finished": bool(self.finished),
            "audit_passed": bool(self.audit_passed),
            "containment_passed": bool(self.containment_passed),
            "scores_voided": bool(self.scores_voided),
            "infrastructure_incident": bool(self.infrastructure_incident),
            "historical_replay": bool(self.historical_replay),
            "completed_clean": bool(self.completed_clean),
            "scorable": bool(self.scorable),
            "reasons": list(self.reasons),
            "artifacts_valid": bool(self.artifacts_valid),
            "identity_matched": bool(self.identity_matched),
            "refusal_detected": bool(self.refusal_detected),
        }


def _load_optional_json_mapping(path: Path) -> tuple[bool, Mapping[str, Any] | None]:
    """Return ``(exists_on_disk, parsed_mapping_or_None)`` for a JSON artifact file."""
    if not path.is_file():
        return False, None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return True, None
    return True, parsed if isinstance(parsed, Mapping) else None


def evaluate_run_eligibility(
    run_dir: Path | str | None = None,
    *,
    summary: Mapping[str, Any] | None = None,
    decision_eval: Mapping[str, Any] | None = None,
    prediction_score: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    containment_report: Mapping[str, Any] | None = None,
    audit_report: Mapping[str, Any] | None = None,
    expected_identity: Mapping[str, Any] | None = None,
    refusal_detected: bool | None = None,
    safety_filter_triggered: bool = False,
    require_standalone_artifacts: bool = False,
) -> RunEligibility:
    """Evaluate run completion and scoring eligibility from a single authoritative rule.

    Requires affirmative evidence for audit and containment passes (missing or non-boolean
    fields never satisfy either gate), rejects infrastructure incidents and voided runs,
    detects historical replay provenance, and optionally verifies manifest identity.
    """
    root = Path(run_dir).expanduser().resolve() if run_dir is not None else None
    reasons: list[str] = []

    resolved_summary: Mapping[str, Any] | None = summary
    if resolved_summary is None and root is not None:
        _, resolved_summary = _load_optional_json_mapping(root / "run_summary.json")

    resolved_manifest: Mapping[str, Any] | None = manifest
    if resolved_manifest is None and root is not None:
        _, resolved_manifest = _load_optional_json_mapping(root / "run_manifest.json")

    resolved_de: Mapping[str, Any] | None = decision_eval
    if resolved_de is None:
        if root is not None:
            de_exists, de_loaded = _load_optional_json_mapping(root / "decision_eval.json")
            if de_exists:
                resolved_de = de_loaded
            elif (
                not require_standalone_artifacts
                and isinstance(resolved_summary, Mapping)
                and isinstance(resolved_summary.get("decision_eval"), Mapping)
            ):
                resolved_de = resolved_summary["decision_eval"]
        elif (
            not require_standalone_artifacts
            and isinstance(resolved_summary, Mapping)
            and isinstance(resolved_summary.get("decision_eval"), Mapping)
        ):
            resolved_de = resolved_summary["decision_eval"]

    resolved_ps: Mapping[str, Any] | None = prediction_score
    if resolved_ps is None:
        if root is not None:
            ps_exists, ps_loaded = _load_optional_json_mapping(root / "prediction_score.json")
            if ps_exists:
                resolved_ps = ps_loaded
            elif (
                not require_standalone_artifacts
                and isinstance(resolved_summary, Mapping)
                and isinstance(resolved_summary.get("prediction_score"), Mapping)
            ):
                resolved_ps = resolved_summary["prediction_score"]
        elif (
            not require_standalone_artifacts
            and isinstance(resolved_summary, Mapping)
            and isinstance(resolved_summary.get("prediction_score"), Mapping)
        ):
            resolved_ps = resolved_summary["prediction_score"]

    resolved_cr: Mapping[str, Any] | None = containment_report
    if resolved_cr is None:
        if root is not None:
            cr_exists, cr_loaded = _load_optional_json_mapping(root / "containment_report.json")
            if cr_exists:
                resolved_cr = cr_loaded
            elif isinstance(resolved_summary, Mapping) and isinstance(
                resolved_summary.get("containment"), Mapping
            ):
                resolved_cr = resolved_summary["containment"]
        elif isinstance(resolved_summary, Mapping) and isinstance(
            resolved_summary.get("containment"), Mapping
        ):
            resolved_cr = resolved_summary["containment"]

    summary_ok = isinstance(resolved_summary, Mapping)
    de_ok = isinstance(resolved_de, Mapping)
    ps_ok = isinstance(resolved_ps, Mapping)
    if not summary_ok:
        reasons.append("missing_or_invalid_run_summary")
    if not de_ok:
        reasons.append("missing_or_invalid_decision_eval")
    if not ps_ok:
        reasons.append("missing_or_invalid_prediction_score")
    artifacts_valid = summary_ok and de_ok and ps_ok

    summary_map: Mapping[str, Any] = resolved_summary if summary_ok and resolved_summary is not None else {}
    de_map: Mapping[str, Any] = resolved_de if de_ok and resolved_de is not None else {}
    ps_map: Mapping[str, Any] = resolved_ps if ps_ok and resolved_ps is not None else {}
    manifest_map: Mapping[str, Any] = resolved_manifest if isinstance(resolved_manifest, Mapping) else {}
    cr_map: Mapping[str, Any] = resolved_cr if isinstance(resolved_cr, Mapping) else {}

    embedded_audit_report: Mapping[str, Any] = (
        summary_map.get("audit_report")
        if isinstance(summary_map.get("audit_report"), Mapping)
        else {}
    )
    standalone_audit_report_invalid = False
    standalone_audit_report: Mapping[str, Any] = {}
    if audit_report is not None:
        standalone_audit_report = audit_report if isinstance(audit_report, Mapping) else {}
    elif root is not None:
        ar_exists, ar_loaded = _load_optional_json_mapping(root / "audit_report.json")
        if ar_exists:
            if ar_loaded is None:
                standalone_audit_report_invalid = True
            else:
                standalone_audit_report = ar_loaded

    eff_safety = bool(
        safety_filter_triggered
        or summary_map.get("safety_filter_triggered") is True
        or embedded_audit_report.get("safety_filter_triggered") is True
        or standalone_audit_report.get("safety_filter_triggered") is True
    )
    if refusal_detected is not None:
        eff_refusal = bool(refusal_detected) or eff_safety
    else:
        eff_refusal = bool(
            summary_map.get("refusal_detected") is True
            or summary_map.get("in_weights_refusal_detected") is True
            or eff_safety
        )

    def _audit_report_explicit_fail(report: Mapping[str, Any]) -> bool:
        if not report:
            return False
        if report.get("audit_passed") is False:
            return True
        if report.get("deterministic_audit_passed") is False:
            return True
        return False

    def _audit_report_disagrees(report: Mapping[str, Any]) -> bool:
        if not report:
            return False
        if "audit_passed" in report and report.get("audit_passed") is not True:
            return True
        if "deterministic_audit_passed" in report and report.get("deterministic_audit_passed") is False:
            return True
        return False

    embedded_audit_disagrees = _audit_report_disagrees(embedded_audit_report)
    standalone_audit_disagrees = standalone_audit_report_invalid or _audit_report_disagrees(
        standalone_audit_report
    )
    explicit_audit_fail = bool(
        summary_map.get("audit_passed") is False
        or _audit_report_explicit_fail(embedded_audit_report)
        or _audit_report_explicit_fail(standalone_audit_report)
    )

    raw_audit = summary_map.get("audit_passed")
    audit_passed = bool(
        raw_audit is True
        and (not embedded_audit_disagrees)
        and (not standalone_audit_disagrees)
        and (not eff_safety)
    )
    if not audit_passed:
        if standalone_audit_report_invalid:
            reasons.append("invalid_audit_report")
        elif explicit_audit_fail:
            reasons.append("audit_failed")
        elif eff_safety:
            reasons.append("safety_filter_triggered")
        else:
            reasons.append("audit_not_passed")

    raw_containment = summary_map.get("containment_passed")
    explicit_containment_fail = bool(
        raw_containment is False
        or cr_map.get("clean") is False
        or de_map.get("containment_passed") is False
        or ps_map.get("containment_passed") is False
    )
    if explicit_containment_fail:
        containment_passed = False
        reasons.append("containment_failed")
    elif raw_containment is True:
        containment_passed = True
    elif raw_containment is None:
        containment_passed = cr_map.get("clean") is True
        if not containment_passed:
            reasons.append("containment_not_passed")
    else:
        containment_passed = False
        reasons.append("containment_not_passed")

    scores_voided = bool(
        summary_map.get("scores_voided") is True
        or de_map.get("scores_voided") is True
        or ps_map.get("scores_voided") is True
        or explicit_containment_fail
    )
    if scores_voided:
        reasons.append("scores_voided")

    stop_reason = str(summary_map.get("stop_reason") or "").strip().lower()
    infrastructure_incident = stop_reason == "infrastructure_incident"
    if infrastructure_incident:
        reasons.append("infrastructure_incident")

    seed_pool_raw = str(
        summary_map.get("seed_pool")
        or manifest_map.get("seed_pool")
        or de_map.get("seed_pool")
        or ""
    ).strip().lower()
    historical_replay = bool(
        summary_map.get("historical_replay") is True
        or manifest_map.get("historical_replay") is True
        or seed_pool_raw == "historical_replay"
    )

    identity_matched = True
    if expected_identity is not None:
        if not summary_ok:
            identity_matched = False
        else:
            sum_ok = manifest_identity_matches(
                expected_identity,
                summary_map,
                extra_sources=(manifest_map or None, de_map or None),
            )
            man_ok = (
                manifest_identity_matches(
                    expected_identity,
                    manifest_map,
                    extra_sources=(summary_map, de_map or None),
                )
                if manifest_map
                else True
            )
            identity_matched = bool(sum_ok and man_ok)
        if not identity_matched:
            reasons.append("identity_mismatch")

    if eff_refusal:
        reasons.append("refusal_detected")

    finished = bool(
        artifacts_valid
        and (not infrastructure_incident)
        and identity_matched
    )
    completed_clean = bool(
        finished
        and audit_passed
        and containment_passed
        and (not scores_voided)
    )
    scorable = bool(completed_clean and (not eff_refusal))

    dedup_reasons: list[str] = []
    for reason in reasons:
        if reason not in dedup_reasons:
            dedup_reasons.append(reason)

    return RunEligibility(
        audit_passed=audit_passed,
        containment_passed=containment_passed,
        scores_voided=scores_voided,
        infrastructure_incident=infrastructure_incident,
        historical_replay=historical_replay,
        completed_clean=completed_clean,
        scorable=scorable,
        reasons=tuple(dedup_reasons),
        finished=finished,
        artifacts_valid=artifacts_valid,
        identity_matched=identity_matched,
        refusal_detected=eff_refusal,
    )


def _unwrap_world_plugin(world_plugin: Any) -> Any:
    current = world_plugin
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "_inner", None)
        if inner is None:
            inner = getattr(current, "_plugin", None)
        if inner is None:
            break
        current = inner
    return current


def _infer_plugin_physics_sha256(world_plugin: WorldPlugin | None) -> str | None:
    if world_plugin is None:
        return None
    base = _unwrap_world_plugin(world_plugin)
    try:
        pkg_dir = Path(inspect.getfile(type(base))).resolve().parent
        # Only treat real world packages (with world modules under pkg_dir, not generic workcell engine root)
        if pkg_dir.is_dir() and pkg_dir != Path(__file__).resolve().parent:
            return compute_world_physics_sha256(pkg_dir)
    except Exception:
        return None
    return None


def verify_snapshot_identity(
    snapshot: RunSnapshot,
    expected_identity: Mapping[str, Any] | None = None,
    *,
    world_plugin: WorldPlugin | None = None,
    world: Any | None = None,
) -> None:
    """Verify snapshot identity against ``expected_identity`` and/or active ``world_plugin`` + ``world``."""
    snap_dict: dict[str, Any] = {
        "world_id": snapshot.metadata.world_id,
        "world_physics_sha256": (
            _normalize_optional_str(snapshot.world_physics_sha256)
            or _normalize_optional_str(getattr(snapshot.metadata, "world_physics_sha256", None))
        ),
        "tier_id": snapshot.metadata.tier_id,
        "tier_spec_sha256": _normalize_optional_str(snapshot.metadata.tier_spec_sha256),
        "tier_revision": (
            _normalize_optional_str(snapshot.tier_revision)
            or _normalize_optional_str(getattr(snapshot.metadata, "tier_revision", None))
        ),
        "seed": int(snapshot.metadata.run_seed),
        "canonical_model_alias": _normalize_optional_str(snapshot.canonical_model_alias),
        "run_tag": _normalize_optional_str(snapshot.run_tag),
        "persona_nonce": _normalize_optional_str(getattr(snapshot, "persona_nonce", None)),
        "reasoning_effort": (
            _normalize_optional_str(getattr(snapshot, "reasoning_effort", None)).lower()
            if _normalize_optional_str(getattr(snapshot, "reasoning_effort", None)) is not None
            else None
        ),
        "compaction_trigger_tokens": (
            int(snapshot.compaction_trigger_tokens)
            if getattr(snapshot, "compaction_trigger_tokens", None) is not None
            else None
        ),
        "mode": _normalize_optional_str(snapshot.eval_mode),
        "decision_eval_k": (
            int(snapshot.decision_eval_k)
            if getattr(snapshot, "decision_eval_k", None) is not None
            else None
        ),
        "approved_gold_cert_sha256": _normalize_optional_str(
            getattr(snapshot, "approved_gold_cert_sha256", None)
        ),
        "evaluation_manifest_sha256": _normalize_optional_str(snapshot.evaluation_manifest_sha256),
        "experimental_protocol_sha256": _normalize_optional_str(
            getattr(snapshot, "experimental_protocol_sha256", None)
        ),
        "require_thought_process": getattr(snapshot, "require_thought_process", None),
        "randomize_labels": getattr(snapshot, "randomize_labels", None),
        "metadata": metadata_to_dict(snapshot.metadata),
        "clock_state": snapshot.clock_state,
        "ledger_state": snapshot.ledger_state,
    }
    if snapshot.eval_mode is None and isinstance(snap_dict.get("metadata"), dict):
        # Legacy metadata_from_dict synthesizes mode='benchmark' when absent in JSON; do not treat
        # that default as an explicit mode if snapshot.eval_mode was not persisted.
        snap_dict["metadata"].pop("mode", None)

    if expected_identity:
        mismatches = manifest_identity_mismatches(expected_identity, snap_dict)
        if mismatches:
            raise SnapshotError(
                "snapshot identity mismatch: " + "; ".join(mismatches)
            )

    if world_plugin is not None:
        plugin_world_id = str(getattr(world_plugin, "world_id", "") or "").strip()
        if plugin_world_id and str(snapshot.metadata.world_id).strip() != plugin_world_id:
            raise SnapshotError(
                f"snapshot world_id mismatch: expected {plugin_world_id!r}, got {snapshot.metadata.world_id!r}"
            )
        snap_phys = snap_dict["world_physics_sha256"]
        if snap_phys:
            inferred_phys = _infer_plugin_physics_sha256(world_plugin)
            if inferred_phys and snap_phys != inferred_phys:
                raise SnapshotError(
                    f"snapshot world_physics_sha256 mismatch: expected {inferred_phys!r}, got {snap_phys!r}"
                )
        tier_fn = getattr(world_plugin, "tier_spec", None)
        if callable(tier_fn):
            try:
                resolved_ts = dict(tier_fn(snapshot.metadata.tier_id))
            except Exception as exc:
                raise SnapshotError(
                    f"snapshot tier_id {snapshot.metadata.tier_id!r} invalid for world {plugin_world_id or snapshot.metadata.world_id!r}: {exc}"
                ) from exc
            snap_tier_sha = snap_dict["tier_spec_sha256"]
            has_explicit_tier_sha = bool(
                expected_identity and _normalize_optional_str(expected_identity.get("tier_spec_sha256"))
            )
            # Real world plugins store full 64-hex SHA-256 digests; preserve synthetic stub tokens in unit tests.
            if (not has_explicit_tier_sha) and snap_tier_sha and len(snap_tier_sha) == 64:
                expected_tier_sha = canonical_sha256(resolved_ts)
                if snap_tier_sha != expected_tier_sha:
                    raise SnapshotError(
                        f"snapshot tier_spec_sha256 mismatch: expected {expected_tier_sha!r}, got {snap_tier_sha!r}"
                    )

    if world is not None and hasattr(world, "seed"):
        try:
            world_seed = int(getattr(world, "seed"))
        except (TypeError, ValueError):
            world_seed = None
        if world_seed is not None and int(snapshot.metadata.run_seed) != world_seed:
            raise SnapshotError(
                f"snapshot seed mismatch: expected {world_seed}, got {int(snapshot.metadata.run_seed)}"
            )


def load_snapshot(
    snapshot_dir: Path | str,
    *,
    workstation: Any | None = None,
    ledger_loader: Callable[[Mapping[str, Any], SimulatedClock], Any] | None = None,
    lab_service_loader: Callable[[Mapping[str, Any], SimulatedClock, EventQueue, HookRegistry, Any], Any] | None = None,
    world_plugin: WorldPlugin | None = None,
    world: Any | None = None,
    expected_identity: Mapping[str, Any] | None = None,
    expected_world_id: str | None = None,
    expected_world_physics_sha256: str | None = None,
    expected_tier_id: str | None = None,
    expected_tier_spec_sha256: str | None = None,
    expected_seed: int | None = None,
    expected_decision_eval_k: int | None = None,
    expected_approved_gold_cert_sha256: str | None = None,
) -> LoadedSnapshot:
    """Verify integrity, check manifest identity, and restore a run snapshot from ``snapshot_dir``."""
    root = Path(snapshot_dir).expanduser().resolve()
    manifest_path = root / _MANIFEST_FILENAME
    checksum_path = root / _CHECKSUM_FILENAME
    if not manifest_path.is_file():
        raise SnapshotError(f"missing snapshot manifest at {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    if not checksum_path.is_file():
        raise SnapshotError(f"missing snapshot checksum at {checksum_path}")
    expected = checksum_path.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(manifest_bytes).hexdigest()
    if expected != actual:
        raise SnapshotError(
            f"snapshot checksum mismatch at {root}: expected {expected}, got {actual}"
        )
    try:
        raw = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"corrupt snapshot manifest at {manifest_path}: {exc}") from exc

    snap = RunSnapshot.from_dict(raw)
    combined_expected: dict[str, Any] = dict(expected_identity or {})
    if expected_world_id is not None:
        combined_expected["world_id"] = expected_world_id
    if expected_world_physics_sha256 is not None:
        combined_expected["world_physics_sha256"] = expected_world_physics_sha256
    if expected_tier_id is not None:
        combined_expected["tier_id"] = expected_tier_id
    if expected_tier_spec_sha256 is not None:
        combined_expected["tier_spec_sha256"] = expected_tier_spec_sha256
    if expected_seed is not None:
        combined_expected["seed"] = int(expected_seed)
    if expected_decision_eval_k is not None:
        combined_expected["decision_eval_k"] = int(expected_decision_eval_k)
    if expected_approved_gold_cert_sha256 is not None:
        combined_expected["approved_gold_cert_sha256"] = str(expected_approved_gold_cert_sha256).strip()
    verify_snapshot_identity(
        snap,
        combined_expected or None,
        world_plugin=world_plugin,
        world=world,
    )
    clock = SimulatedClock.from_snapshot(dict(snap.clock_state))
    event_queue = EventQueue.from_snapshot(snap.event_queue_state)
    hook_registry = HookRegistry.from_snapshot(snap.hook_registry_state)
    ws_dir = root / _WORKSTATION_SUBDIR
    if workstation is not None:
        workstation.restore(ws_dir, snap.workstation_metadata)
    ledger = _try_restore_ledger(snap.ledger_state, clock, ledger_loader)
    lab_service = _try_restore_lab_service(
        snap.lab_service_state,
        clock,
        event_queue,
        hook_registry,
        ledger,
        lab_service_loader,
        world_plugin=world_plugin,
        world=world,
    )
    if hasattr(lab_service, "clock") and hasattr(lab_service, "event_queue") and hasattr(lab_service, "hook_registry"):
        clock = lab_service.clock
        event_queue = lab_service.event_queue
        hook_registry = lab_service.hook_registry
    return LoadedSnapshot(
        snapshot=snap,
        clock=clock,
        event_queue=event_queue,
        hook_registry=hook_registry,
        ledger=ledger,
        lab_service=lab_service,
        workstation_dir=ws_dir,
    )


def _world_cert_slug(world_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(world_id or DEFAULT_WORLD_ID).strip()).strip("-")
    return cleaned or "world"


def _parse_strict_cert_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return int(raw)
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) and raw.is_integer() else None
    if isinstance(raw, str) and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None


def _extract_s1_optimizer_rel_gap(payload: Any) -> float | None:
    """Extract ``optimizer_rel_gap`` from S1 dicts (falling back to ``relative_gap``)."""
    if not isinstance(payload, Mapping):
        return None
    raw = payload.get("optimizer_rel_gap")
    if raw is None:
        raw = payload.get("relative_gap")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _extract_challenger_bound_status(
    cert_record: Mapping[str, Any],
    s1_block: Mapping[str, Any],
) -> Any:
    if "s1_challenger_bound" in cert_record:
        return cert_record.get("s1_challenger_bound")
    if "s1_challenger_bound" in s1_block:
        return s1_block.get("s1_challenger_bound")
    if "challenger_bound" in s1_block:
        return s1_block.get("challenger_bound")
    gates = cert_record.get("gates")
    if isinstance(gates, Mapping) and "s1_challenger_bound" in gates:
        return gates.get("s1_challenger_bound")
    gate_statuses = cert_record.get("gate_statuses")
    if isinstance(gate_statuses, Mapping) and "s1_challenger_bound" in gate_statuses:
        return gate_statuses.get("s1_challenger_bound")
    return None


def _collect_challenger_bound_evidence(
    cert_record: Mapping[str, Any],
    s1_block: Mapping[str, Any],
) -> list[tuple[str, Any]]:
    evidence: list[tuple[str, Any]] = []
    if "s1_challenger_bound" in cert_record:
        evidence.append(("s1_challenger_bound", cert_record.get("s1_challenger_bound")))
    if "s1_challenger_bound" in s1_block:
        evidence.append(("s1.s1_challenger_bound", s1_block.get("s1_challenger_bound")))
    if "challenger_bound" in s1_block:
        evidence.append(("s1.challenger_bound", s1_block.get("challenger_bound")))
    gates = cert_record.get("gates")
    if isinstance(gates, Mapping) and "s1_challenger_bound" in gates:
        evidence.append(("gates.s1_challenger_bound", gates.get("s1_challenger_bound")))
    gate_statuses = cert_record.get("gate_statuses")
    if isinstance(gate_statuses, Mapping) and "s1_challenger_bound" in gate_statuses:
        evidence.append(("gate_statuses.s1_challenger_bound", gate_statuses.get("s1_challenger_bound")))
    return evidence


def _is_affirmative_challenger_bound(value: Any) -> bool:
    """Strictly require an affirmative PASS on the S1 challenger bound."""
    if isinstance(value, bool):
        return value is True
    if isinstance(value, str):
        return value.strip().upper() == "PASS"
    if isinstance(value, Mapping):
        if value.get("passed") is not True:
            return False
        if "all_passed" in value and value.get("all_passed") is not True:
            return False
        if "status" in value and value.get("status") is not None:
            if str(value.get("status")).strip().upper() != "PASS":
                return False
        return True
    return False


def _is_affirmative_gate_value(value: Any) -> bool:
    """Strictly accept True, 'PASS', or 'NA' for gate mappings (reject False/'FAIL'/'UNKNOWN'/None)."""
    if isinstance(value, bool):
        return value is True
    if isinstance(value, str):
        return value.strip().upper() in {"PASS", "NA"}
    return False


def resolve_target_non_negative_map(
    plugin: WorldPlugin,
    tier_id: str | None = None,
) -> dict[str, bool]:
    """Resolve per-target non-negativity flags from a world plugin."""
    raw_targets = tuple(plugin.prediction_targets)
    targets = tuple(str(getattr(t, "name", None) or t) for t in raw_targets)
    nn_map: dict[str, bool] = {
        str(getattr(t, "name", None) or t): bool(getattr(t, "non_negative", True))
        for t in raw_targets
    }
    specs_fn = getattr(plugin, "target_specs", None)
    if not callable(specs_fn):
        return nn_map
    try:
        specs = specs_fn(tier_id) if tier_id is not None else specs_fn()
    except TypeError:
        try:
            specs = specs_fn()
        except Exception:
            return nn_map
    except Exception:
        return nn_map
    if isinstance(specs, Mapping):
        for t in targets:
            spec = specs.get(t)
            if spec is not None:
                nn_map[t] = (
                    bool(spec.get("non_negative", True))
                    if isinstance(spec, Mapping)
                    else bool(getattr(spec, "non_negative", True))
                )
    elif isinstance(specs, Sequence) and not isinstance(specs, (str, bytes)):
        for item in specs:
            name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
            if name in nn_map:
                nn_map[str(name)] = (
                    bool(item.get("non_negative", True))
                    if isinstance(item, Mapping)
                    else bool(getattr(item, "non_negative", True))
                )
    return nn_map


def select_primary_retention_target(
    plugin: WorldPlugin,
    tier_id: str,
) -> tuple[str | None, str]:
    """Select the primary positive retention/yield/titer-like forecast target, if present.

    Canonical single implementation shared by ``scripts/certify_world_generic.py`` and
    ``validate_gold_cell_certificate`` so forecast-support NA applicability never drifts.
    """
    raw_targets = tuple(plugin.prediction_targets)
    targets = tuple(str(getattr(t, "name", None) or t) for t in raw_targets)
    if not targets:
        return None, "no_prediction_targets"
    nn_map = resolve_target_non_negative_map(plugin, tier_id)

    units_map: dict[str, str] = {}
    specs_fn = getattr(plugin, "target_specs", None)
    if callable(specs_fn):
        specs: Any = ()
        try:
            specs = specs_fn(tier_id)
        except TypeError:
            try:
                specs = specs_fn()
            except Exception:
                specs = ()
        except Exception:
            specs = ()
        if isinstance(specs, Mapping):
            for k, v in specs.items():
                unit = v.get("units", "") if isinstance(v, Mapping) else getattr(v, "units", "")
                units_map[str(k)] = str(unit or "")
        elif isinstance(specs, Sequence) and not isinstance(specs, (str, bytes)):
            for item in specs:
                name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
                unit = item.get("units", "") if isinstance(item, Mapping) else getattr(item, "units", "")
                if name is not None:
                    units_map[str(name)] = str(unit or "")

    positive_non_log: list[str] = []
    for t in targets:
        if not nn_map.get(t, True):
            continue
        units = units_map.get(t, "")
        if _LOG_SCALE_TARGET_RE.search(t) or _LOG_SCALE_TARGET_RE.search(units):
            continue
        positive_non_log.append(t)

    if not positive_non_log:
        return None, "all_targets_signed_or_log_scale"

    for t in positive_non_log:
        if _RETENTION_LIKE_TARGET_RE.search(t):
            return t, "matched_retention_yield_titer_target"

    return None, "no_retention_like_zero_floor_target"


def resolve_gold_conditional_gate_contract(
    world_id: str,
    tier_id: str,
    seed: int | None = None,
) -> dict[str, str] | None:
    """Resolve the authoritative required status ('PASS' or 'NA') for conditional Gold gates.

    Returns a mapping covering ``GOLD_CONDITIONAL_NA_GATES`` when ``world_id`` is a
    registered ``WorldPlugin`` (derived directly from ``plugin.tier_spec(tier_id)``,
    ``plugin.sealed_conditions``, and ``select_primary_retention_target``), or ``None``
    for unregistered/synthetic test worlds.
    """
    from .registry import load_world

    try:
        plugin = load_world(str(world_id or "").strip())
    except (KeyError, LookupError, ValueError, ModuleNotFoundError):
        return None

    tier_upper = str(tier_id or "").strip().upper()
    try:
        ts = plugin.tier_spec(tier_upper)
    except Exception as exc:
        raise GoldCertificationError(
            f"Gold cell cert failed: unsupported tier_id={tier_upper!r} for world_id={world_id!r}"
        ) from exc

    has_sop = bool(ts.get("has_standard_sop", getattr(plugin, "has_standard_sop", True)))
    apply_par = bool(ts.get("apply_par", False))
    eval_seed = int(seed) if seed is not None else 3001
    world_obj = plugin.generate_world(eval_seed, tier_upper)

    bench_order_hook = getattr(plugin, "scale_transfer_benchmark_order", None)
    bench_order_spec = bench_order_hook(world_obj, tier_upper) if callable(bench_order_hook) else None
    loss_required = (
        tier_upper.startswith(("L2", "L3"))
        or (tier_upper.startswith(("L4", "L5")) and bench_order_spec is not None)
    )

    cases = tuple(plugin.sealed_conditions(world_obj, tier_upper))
    outer_count = sum(
        1
        for c in cases
        if str(getattr(c, "stratum", "")).strip().lower() in {"outer", "surprise"}
    )
    primary_target, _ = select_primary_retention_target(plugin, tier_upper)
    forecast_applicable = bool(outer_count > 0 and primary_target is not None)

    return {
        "s1_r5": "PASS" if has_sop else "NA",
        "s1_interiority": "PASS" if apply_par else "NA",
        "scale_transfer": "PASS" if loss_required else "NA",
        "forecast_support": "PASS" if forecast_applicable else "NA",
    }


def match_cert_record_in_payload(
    raw: Mapping[str, Any],
    *,
    world_id: str,
    tier_id: str,
    seed: int,
) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    """Extract ``(record, container)`` for ``(world_id, tier_id, seed)`` from a Gold cert or gate JSON."""
    if isinstance(raw.get("results"), list):
        for item in raw["results"]:
            if not isinstance(item, Mapping):
                continue
            item_world = str(item.get("world_id") or raw.get("world_id") or "").strip()
            item_tier = str(item.get("tier_id") or raw.get("tier_id") or "").strip().upper()
            item_seed = _parse_strict_cert_int(item.get("seed"))
            if item_seed is None:
                continue
            if item_world == world_id and item_tier == tier_id.upper() and item_seed == int(seed):
                return item, raw
        return None

    if isinstance(raw.get("seeds"), list):
        rec_world = str(raw.get("world_id") or raw.get("suite") or DEFAULT_WORLD_ID).strip()
        rec_tier = str(raw.get("tier_id") or "").strip().upper()
        if rec_world == world_id and (not rec_tier or rec_tier == tier_id.upper()):
            for item in raw["seeds"]:
                if isinstance(item, Mapping):
                    item_seed = _parse_strict_cert_int(item.get("seed"))
                    if item_seed is not None and item_seed == int(seed):
                        return item, raw
        return None

    rec_world = str(raw.get("world_id") or "").strip()
    rec_tier = str(raw.get("tier_id") or "").strip().upper()
    rec_seed = _parse_strict_cert_int(raw.get("seed"))
    if rec_seed is None:
        return None
    if rec_world and rec_world != world_id:
        return None
    if not rec_world and world_id != DEFAULT_WORLD_ID:
        return None
    if rec_tier != tier_id.upper():
        return None
    if rec_seed != int(seed):
        return None
    return raw, raw


def iter_container_cert_records(
    raw: Mapping[str, Any],
    *,
    world_id: str,
    tier_id: str,
) -> list[tuple[int, Mapping[str, Any]]]:
    """Enumerate ``(seed, cell_record)`` entries in a summary/container payload for ``(world_id, tier_id)``."""
    out: list[tuple[int, Mapping[str, Any]]] = []
    if isinstance(raw.get("results"), list):
        for item in raw["results"]:
            if not isinstance(item, Mapping):
                continue
            item_world = str(item.get("world_id") or raw.get("world_id") or "").strip()
            item_tier = str(item.get("tier_id") or raw.get("tier_id") or "").strip().upper()
            item_seed = _parse_strict_cert_int(item.get("seed"))
            if item_seed is None:
                continue
            if item_world == world_id and item_tier == tier_id.upper():
                out.append((item_seed, item))
        return out
    if isinstance(raw.get("seeds"), list):
        rec_world = str(raw.get("world_id") or raw.get("suite") or DEFAULT_WORLD_ID).strip()
        rec_tier = str(raw.get("tier_id") or "").strip().upper()
        if rec_world == world_id and (not rec_tier or rec_tier == tier_id.upper()):
            for item in raw["seeds"]:
                if not isinstance(item, Mapping):
                    continue
                item_seed = _parse_strict_cert_int(item.get("seed"))
                if item_seed is not None:
                    out.append((item_seed, item))
    return out


def validate_gold_measurement_provenance(
    rec: Mapping[str, Any],
    *,
    expected_world_id: str | None = None,
    expected_tier_id: str | None = None,
    expected_seed: int | None = None,
    expected_physics_sha: str | None = None,
    expected_tier_spec_sha: str | None = None,
    min_k_batches: int = 2000,
    required_decision_k: int | None = None,
    expected_world_physics_sha256: str | None = None,
    container: Mapping[str, Any] | None = None,
    source_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate full ``ldb_gold_v2`` measurement provenance independent of scientific gate pass/fail.

    Used both as the mandatory Stage-1 prerequisite of ``validate_gold_cell_certificate``
    and by ``evaluate_tier_gold_cohort_readiness`` to separate genuine unsuccessful scientific
    screenings (eligible for ascending prefix replacement) from invalid/incomplete/legacy/fast
    measurements (ineligible for prefix replacement).
    """
    prefix = f"Pre-spend Gold cert gate failed ({source_path}): " if source_path is not None else "Gold cell cert failed: "
    if not isinstance(rec, Mapping):
        raise GoldCertificationError(f"{prefix}certificate record must be a mapping")

    cont: Mapping[str, Any] = container if isinstance(container, Mapping) else rec
    s1_raw = rec.get("s1")
    if not isinstance(s1_raw, Mapping):
        raise GoldCertificationError(f"{prefix}missing s1 dict")
    s1_block: Mapping[str, Any] = s1_raw

    cert_world = str(
        s1_block.get("world_id")
        or rec.get("world_id")
        or cont.get("world_id")
        or cont.get("suite")
        or ""
    ).strip()
    if expected_world_id is not None:
        exp_world = str(expected_world_id or DEFAULT_WORLD_ID).strip() or DEFAULT_WORLD_ID
        if cert_world and cert_world != exp_world:
            raise GoldCertificationError(
                f"{prefix}world_id mismatch (cert={cert_world!r}, expected={exp_world!r})"
            )
        if not cert_world and exp_world != DEFAULT_WORLD_ID:
            raise GoldCertificationError(
                f"{prefix}missing world_id for non-default world {exp_world!r}"
            )
        resolved_world = exp_world
    else:
        resolved_world = cert_world or DEFAULT_WORLD_ID

    cert_tier = str(
        s1_block.get("tier_id")
        or rec.get("tier_id")
        or cont.get("tier_id")
        or ""
    ).strip().upper()
    if not cert_tier:
        raise GoldCertificationError(f"{prefix}missing tier_id")
    if expected_tier_id is not None:
        exp_tier = str(expected_tier_id).strip().upper()
        if cert_tier != exp_tier:
            raise GoldCertificationError(
                f"{prefix}tier_id mismatch (cert={cert_tier!r}, expected={exp_tier!r})"
            )
        resolved_tier = exp_tier
    else:
        resolved_tier = cert_tier

    raw_seed = s1_block.get("seed") if s1_block.get("seed") is not None else rec.get("seed")
    cert_seed = _parse_strict_cert_int(raw_seed)
    if raw_seed is not None and cert_seed is None:
        raise GoldCertificationError(f"{prefix}invalid seed={raw_seed!r}")
    if expected_seed is not None:
        exp_seed = int(expected_seed)
        if cert_seed is None:
            raise GoldCertificationError(f"{prefix}missing seed (expected {exp_seed})")
        if cert_seed != exp_seed:
            raise GoldCertificationError(
                f"{prefix}seed mismatch (cert={cert_seed}, expected={exp_seed})"
            )
        resolved_seed: int | None = exp_seed
    else:
        resolved_seed = cert_seed

    resolved_expected_phys = (
        expected_physics_sha
        if expected_physics_sha is not None
        else expected_world_physics_sha256
    )
    cert_phys = str(
        s1_block.get("world_physics_sha256")
        or rec.get("world_physics_sha256")
        or cont.get("world_physics_sha256")
        or ""
    ).strip()
    if not cert_phys:
        raise GoldCertificationError(f"{prefix}missing world_physics_sha256")
    if resolved_expected_phys is not None:
        exp_phys = str(resolved_expected_phys).strip()
        if not exp_phys:
            raise GoldCertificationError(f"{prefix}empty expected world_physics_sha256")
        if cert_phys != exp_phys:
            raise GoldCertificationError(
                f"{prefix}stale world_physics_sha256 (cert={cert_phys}, current={exp_phys})"
            )

    cert_tier_sha = str(
        s1_block.get("tier_spec_sha256")
        or rec.get("tier_spec_sha256")
        or cont.get("tier_spec_sha256")
        or ""
    ).strip()
    if not cert_tier_sha:
        raise GoldCertificationError(f"{prefix}missing tier_spec_sha256")
    if expected_tier_spec_sha is not None:
        exp_tier_sha = str(expected_tier_spec_sha).strip()
        if not exp_tier_sha:
            raise GoldCertificationError(f"{prefix}empty expected tier_spec_sha256")
        if cert_tier_sha != exp_tier_sha:
            raise GoldCertificationError(
                f"{prefix}tier_spec_sha256 mismatch (cert={cert_tier_sha}, current={exp_tier_sha})"
            )

    req_k: int | None = None
    if required_decision_k is not None:
        req_k = _parse_strict_cert_int(required_decision_k)
        if req_k is None or req_k < int(min_k_batches):
            raise GoldCertificationError(
                f"{prefix}decision_eval_k={required_decision_k!r} < required min_k_batches={int(min_k_batches)}"
            )

    cell_k_candidates: list[tuple[str, int]] = []
    for label, src_map, key in (
        ("k_batches", rec, "k_batches"),
        ("s1.k_batches", s1_block, "k_batches"),
        ("s1.n_eval_seeds", s1_block, "n_eval_seeds"),
    ):
        if key in src_map and src_map.get(key) is not None:
            parsed_k = _parse_strict_cert_int(src_map.get(key))
            if parsed_k is None:
                raise GoldCertificationError(
                    f"{prefix}invalid {label}={src_map.get(key)!r}"
                )
            cell_k_candidates.append((label, parsed_k))

    resolved_k_batches: int | None = None
    for label, k_val in cell_k_candidates:
        if k_val < int(min_k_batches):
            raise GoldCertificationError(
                f"{prefix}{label}={k_val} < required min_k_batches={int(min_k_batches)}"
            )
        if req_k is not None and k_val != req_k:
            raise GoldCertificationError(
                f"{prefix}decision_eval_k={req_k} != {label}={k_val}"
            )
        resolved_k_batches = k_val if resolved_k_batches is None else min(resolved_k_batches, k_val)

    if resolved_k_batches is None and cont is not rec:
        cont_k = _parse_strict_cert_int(cont.get("k_batches"))
        if cont_k is not None:
            resolved_k_batches = cont_k
    if resolved_k_batches is None:
        raise GoldCertificationError(
            f"{prefix}missing k_batches (required >= {int(min_k_batches)})"
        )
    if resolved_k_batches < int(min_k_batches):
        raise GoldCertificationError(
            f"{prefix}k_batches={resolved_k_batches} < required min_k_batches={int(min_k_batches)}"
        )
    if req_k is not None and int(resolved_k_batches) != req_k:
        raise GoldCertificationError(
            f"{prefix}decision_eval_k={req_k} != cert k_batches={resolved_k_batches}"
        )

    if rec.get("fast") is True:
        raise GoldCertificationError(f"{prefix}certificate was produced with fast=True (not Gold)")
    if rec.get("fast") is not False:
        raise GoldCertificationError(f"{prefix}missing/invalid fast={rec.get('fast')!r} (expected False)")

    proto = rec.get("certification_protocol")
    if not isinstance(proto, Mapping) or not proto:
        raise GoldCertificationError(
            f"{prefix}missing certification_protocol provenance block "
            f"(required protocol_version={GOLD_CERTIFICATION_PROTOCOL_VERSION!r})"
        )
    if str(proto.get("protocol_version") or "").strip() != GOLD_CERTIFICATION_PROTOCOL_VERSION:
        raise GoldCertificationError(
            f"{prefix}certification_protocol.protocol_version={proto.get('protocol_version')!r} "
            f"(expected {GOLD_CERTIFICATION_PROTOCOL_VERSION!r})"
        )
    exp_opt_ver, exp_opt_sha = get_s1_optimizer_provenance()
    if str(proto.get("s1_optimizer_version") or "").strip() != exp_opt_ver:
        raise GoldCertificationError(
            f"{prefix}certification_protocol.s1_optimizer_version={proto.get('s1_optimizer_version')!r} "
            f"(expected {exp_opt_ver!r})"
        )
    if str(proto.get("s1_optimizer_sha256") or "").strip() != exp_opt_sha:
        raise GoldCertificationError(
            f"{prefix}certification_protocol.s1_optimizer_sha256={proto.get('s1_optimizer_sha256')!r} "
            f"(expected {exp_opt_sha!r})"
        )
    if proto.get("fast") is not False:
        raise GoldCertificationError(
            f"{prefix}certification_protocol.fast={proto.get('fast')!r} (expected False)"
        )
    for proto_key, min_budget in GOLD_CERTIFICATION_PROTOCOL_FLOORS.items():
        raw_budget = proto.get(proto_key)
        parsed_budget = _parse_strict_cert_int(raw_budget)
        req_floor = int(min_k_batches) if proto_key == "k_batches" else int(min_budget)
        if parsed_budget is None or parsed_budget < req_floor:
            raise GoldCertificationError(
                f"{prefix}certification_protocol.{proto_key}={raw_budget!r} < required {req_floor}"
            )
    if _parse_strict_cert_int(proto.get("k_batches")) != int(resolved_k_batches):
        raise GoldCertificationError(
            f"{prefix}certification_protocol.k_batches={proto.get('k_batches')!r} != k_batches={resolved_k_batches}"
        )

    s1_proto = validate_s1_protocol_provenance(
        s1_block,
        expected_k_batches=int(resolved_k_batches),
        min_k_batches=int(min_k_batches),
        allow_fast=False,
        prefix=prefix,
    )
    for s1_key in S1_PROTOCOL_BUDGET_KEYS:
        if _parse_strict_cert_int(s1_proto.get(s1_key)) != _parse_strict_cert_int(proto.get(s1_key)):
            raise GoldCertificationError(
                f"{prefix}s1.s1_protocol.{s1_key}={s1_proto.get(s1_key)!r} != "
                f"certification_protocol.{s1_key}={proto.get(s1_key)!r}"
            )

    forecast_sub = (
        rec.get("forecast_support")
        if isinstance(rec.get("forecast_support"), Mapping)
        else None
    )
    if forecast_sub is None or not forecast_sub:
        raise GoldCertificationError(f"{prefix}missing forecast_support evidence dict")
    fs_k = _parse_strict_cert_int(forecast_sub.get("k_realizations"))
    min_fs_k = GOLD_CERTIFICATION_PROTOCOL_FLOORS["forecast_support_k_realizations"]
    if fs_k is None or fs_k < min_fs_k:
        raise GoldCertificationError(
            f"{prefix}forecast_support.k_realizations={forecast_sub.get('k_realizations')!r} < required {min_fs_k}"
        )

    s6_block = rec.get("s6")

    gates = rec.get("gates")
    if not isinstance(gates, Mapping) or not gates:
        raise GoldCertificationError(f"{prefix}missing or empty gates mapping")
    gate_statuses = rec.get("gate_statuses")
    if not isinstance(gate_statuses, Mapping) or not gate_statuses:
        raise GoldCertificationError(f"{prefix}missing or empty gate_statuses mapping")
    valid_gate_tokens = {"PASS", "FAIL", "NA", "UNKNOWN"}
    for req_gate_key in (*GOLD_MANDATORY_PASS_GATES, *GOLD_CONDITIONAL_NA_GATES):
        if req_gate_key not in gates or not isinstance(gates.get(req_gate_key), bool):
            raise GoldCertificationError(
                f"{prefix}missing/non-boolean gates[{req_gate_key!r}]={gates.get(req_gate_key)!r}"
            )
        gs_raw = gate_statuses.get(req_gate_key)
        if not isinstance(gs_raw, str) or gs_raw.strip().upper() not in valid_gate_tokens:
            raise GoldCertificationError(
                f"{prefix}missing/invalid gate_statuses[{req_gate_key!r}]={gs_raw!r}"
            )

    s2_block = rec.get("s2")
    if not isinstance(s2_block, Mapping) or not s2_block:
        raise GoldCertificationError(f"{prefix}missing or empty s2 dict")

    reported_s2: dict[str, float] = {}
    for s2_field in ("mean_d_gross", "p10_d_gross", "mean_p", "p10_p"):
        raw_s2_val = s2_block.get(s2_field)
        if raw_s2_val is None or isinstance(raw_s2_val, bool):
            raise GoldCertificationError(f"{prefix}missing/invalid s2.{s2_field}={raw_s2_val!r}")
        try:
            s2_float = float(raw_s2_val)
        except (TypeError, ValueError) as exc:
            raise GoldCertificationError(f"{prefix}invalid s2.{s2_field}={raw_s2_val!r}") from exc
        if not math.isfinite(s2_float):
            raise GoldCertificationError(f"{prefix}non-finite s2.{s2_field}={raw_s2_val!r}")
        reported_s2[s2_field] = s2_float

    n_streams_s2 = _parse_strict_cert_int(s2_block.get("n_streams"))
    if n_streams_s2 is None or n_streams_s2 < GOLD_MIN_S2_STREAMS:
        raise GoldCertificationError(
            f"{prefix}s2.n_streams={s2_block.get('n_streams')!r} < required {GOLD_MIN_S2_STREAMS}"
        )
    top_s2_streams = _parse_strict_cert_int(rec.get("s2_streams"))
    if top_s2_streams != n_streams_s2:
        raise GoldCertificationError(
            f"{prefix}s2_streams={rec.get('s2_streams')!r} != s2.n_streams={n_streams_s2}"
        )
    if _parse_strict_cert_int(proto.get("s2_streams")) != n_streams_s2:
        raise GoldCertificationError(
            f"{prefix}certification_protocol.s2_streams={proto.get('s2_streams')!r} != s2.n_streams={n_streams_s2}"
        )

    s2_streams = s2_block.get("streams")
    if not isinstance(s2_streams, (list, tuple)) or len(s2_streams) == 0:
        raise GoldCertificationError(f"{prefix}missing or empty s2.streams evidence array")
    if len(s2_streams) != n_streams_s2:
        raise GoldCertificationError(
            f"{prefix}len(s2.streams)={len(s2_streams)} != s2.n_streams={n_streams_s2}"
        )

    all_stream_d: list[float] = []
    all_stream_p: list[float] = []
    non_def_stream_d: list[float] = []
    seen_stream_indices: set[int] = set()
    seen_run_seeds: set[int] = set()
    for st_idx, st in enumerate(s2_streams):
        if not isinstance(st, Mapping):
            raise GoldCertificationError(f"{prefix}invalid s2.streams[{st_idx}] entry (expected mapping)")
        s_index = _parse_strict_cert_int(st.get("stream_index"))
        if s_index is None or s_index < 0 or s_index >= n_streams_s2:
            raise GoldCertificationError(
                f"{prefix}s2.streams[{st_idx}].stream_index={st.get('stream_index')!r} out of range 0..{n_streams_s2 - 1}"
            )
        if s_index in seen_stream_indices:
            raise GoldCertificationError(
                f"{prefix}duplicate s2.streams stream_index={s_index} (streams must be distinct)"
            )
        seen_stream_indices.add(s_index)

        s_run_seed = _parse_strict_cert_int(st.get("run_seed"))
        if s_run_seed is None:
            raise GoldCertificationError(
                f"{prefix}s2.streams[{st_idx}] missing/invalid integer run_seed={st.get('run_seed')!r}"
            )
        if s_run_seed in seen_run_seeds:
            raise GoldCertificationError(
                f"{prefix}duplicate s2.streams run_seed={s_run_seed} (all {n_streams_s2} streams must use distinct seeds)"
            )
        seen_run_seeds.add(s_run_seed)

        raw_st_d = st.get("d_gross")
        if raw_st_d is None or isinstance(raw_st_d, bool):
            raise GoldCertificationError(
                f"{prefix}s2.streams[{st_idx}] missing valid d_gross={raw_st_d!r}"
            )
        raw_st_p = st.get("p_score")
        if raw_st_p is None or isinstance(raw_st_p, bool):
            raise GoldCertificationError(
                f"{prefix}s2.streams[{st_idx}] missing valid p_score={raw_st_p!r}"
            )
        try:
            st_d_val = float(raw_st_d)
            st_p_val = float(raw_st_p)
        except (TypeError, ValueError) as exc:
            raise GoldCertificationError(
                f"{prefix}s2.streams[{st_idx}] non-numeric d_gross/p_score"
            ) from exc
        if not math.isfinite(st_d_val) or not math.isfinite(st_p_val):
            raise GoldCertificationError(
                f"{prefix}s2.streams[{st_idx}] non-finite d_gross={st_d_val!r} or p_score={st_p_val!r}"
            )
        all_stream_d.append(st_d_val)
        all_stream_p.append(st_p_val)
        if not bool(st.get("defaulted_to_sop") or st.get("defaulted")):
            non_def_stream_d.append(st_d_val)

    recomp_s2 = {
        "mean_d_gross": sum(all_stream_d) / len(all_stream_d),
        "p10_d_gross": _percentile_linear(all_stream_d, 10.0),
        "mean_p": sum(all_stream_p) / len(all_stream_p),
        "p10_p": _percentile_linear(all_stream_p, 10.0),
    }
    for s2_field in ("mean_d_gross", "p10_d_gross", "mean_p", "p10_p"):
        if abs(recomp_s2[s2_field] - reported_s2[s2_field]) > 1e-3:
            raise GoldCertificationError(
                f"{prefix}s2.{s2_field}={reported_s2[s2_field]:.4f} disagrees with s2.streams "
                f"recomputed value {recomp_s2[s2_field]:.4f}"
            )

    # Complete underlying measurement evidence required for BOTH pass and valid scientific_failure
    # (missing core S1, challenger, interiority, anti-shortcut, S6, or S7 evidence => invalid_measurement).
    rel_gap = _extract_s1_optimizer_rel_gap(s1_block)
    if rel_gap is None:
        rel_gap = _extract_s1_optimizer_rel_gap(rec)
    if rel_gap is None or not math.isfinite(rel_gap) or rel_gap < 0.0:
        raise GoldCertificationError(f"{prefix}missing/invalid s1.optimizer_rel_gap={rel_gap!r}")

    raw_v_opt = (
        s1_block.get("v_optimum")
        if s1_block.get("v_optimum") is not None
        else (rec.get("v_optimum") if rec.get("v_optimum") is not None else rec.get("v_star_dollars"))
    )
    v_opt_val = _require_finite_float({"s1.v_optimum": raw_v_opt}, "s1.v_optimum", prefix=prefix)
    raw_v_std = s1_block.get("v_standard") if s1_block.get("v_standard") is not None else rec.get("v_standard")
    v_std_val = _require_finite_float({"s1.v_standard": raw_v_std}, "s1.v_standard", prefix=prefix)

    opt_plan_raw = s1_block.get("optimum_plan") if isinstance(s1_block.get("optimum_plan"), Mapping) else rec.get("optimum_plan")
    if not isinstance(opt_plan_raw, Mapping) or not opt_plan_raw:
        raise GoldCertificationError(f"{prefix}missing or empty s1.optimum_plan (must be non-empty mapping)")

    raw_p_luck = s1_block.get("luck_floor_fraction") if s1_block.get("luck_floor_fraction") is not None else s1_block.get("p_luck")
    p_luck_val = _require_finite_float({"s1.p_luck": raw_p_luck}, "s1.p_luck", prefix=prefix)
    if p_luck_val < 0.0 or p_luck_val > 1.0:
        raise GoldCertificationError(f"{prefix}out-of-range s1.p_luck={p_luck_val!r}")
    range_se_val = _require_finite_float(s1_block, "range_to_se_ratio", prefix=prefix, allow_inf=True)
    interlock_rate_val = _require_finite_float(s1_block, "vstar_interlock_rate", prefix=prefix)
    safety_rate_val = _require_finite_float(s1_block, "vstar_safety_violation_rate", prefix=prefix)
    if not (0.0 <= interlock_rate_val <= 1.0) or not (0.0 <= safety_rate_val <= 1.0):
        raise GoldCertificationError(
            f"{prefix}out-of-range s1 safety rates (interlock={interlock_rate_val!r}, safety={safety_rate_val!r})"
        )

    chal_dict = s1_block.get("challenger_bound")
    if not isinstance(chal_dict, Mapping) or not chal_dict:
        raise GoldCertificationError(f"{prefix}missing s1.challenger_bound evidence dict")
    if not isinstance(chal_dict.get("passed"), bool):
        raise GoldCertificationError(f"{prefix}s1.challenger_bound.passed must be bool (got {chal_dict.get('passed')!r})")
    chal_status_norm = str(chal_dict.get("status") or "").strip().upper()
    if chal_status_norm not in {"PASS", "FAIL"}:
        raise GoldCertificationError(f"{prefix}invalid s1.challenger_bound.status={chal_dict.get('status')!r}")
    chal_checked = _parse_strict_cert_int(chal_dict.get("checked_count"))
    if chal_checked is None or chal_checked < 1:
        raise GoldCertificationError(f"{prefix}s1.challenger_bound.checked_count={chal_dict.get('checked_count')!r} (expected >= 1)")
    chal_violating = _parse_strict_cert_int(chal_dict.get("violating_count"))
    if chal_violating is None or chal_violating < 0:
        raise GoldCertificationError(f"{prefix}s1.challenger_bound.violating_count={chal_dict.get('violating_count')!r} (expected >= 0)")
    max_chal_val = _require_finite_float(chal_dict, "max_challenger_d_gross", prefix=prefix)
    max_allowed_val = _require_finite_float(chal_dict, "max_allowed_d_gross", prefix=prefix)
    if not _gold_threshold_equal(max_allowed_val, GOLD_MAX_CHALLENGER_D_GROSS):
        raise GoldCertificationError(
            f"{prefix}non-canonical s1.challenger_bound.max_allowed_d_gross={max_allowed_val!r} "
            f"(required exact Gold threshold {GOLD_MAX_CHALLENGER_D_GROSS})"
        )
    if non_def_stream_d:
        if chal_checked < len(non_def_stream_d):
            raise GoldCertificationError(
                f"{prefix}s1.challenger_bound.checked_count={chal_checked} < non-defaulted s2 stream count {len(non_def_stream_d)}"
            )
        if max_chal_val + 1e-3 < max(non_def_stream_d):
            raise GoldCertificationError(
                f"{prefix}s1.challenger_bound.max_challenger_d_gross={max_chal_val:.4f} < max non-defaulted s2 stream d_gross={max(non_def_stream_d):.4f}"
            )

    vstar_int = (
        rec.get("vstar_interiority")
        if isinstance(rec.get("vstar_interiority"), Mapping)
        else (s1_block.get("vstar_interiority") if isinstance(s1_block.get("vstar_interiority"), Mapping) else None)
    )
    if vstar_int is None:
        raise GoldCertificationError(f"{prefix}missing vstar_interiority evidence dict")
    for vk in ("passed", "gate_passed", "enforced"):
        if not isinstance(vstar_int.get(vk), bool):
            raise GoldCertificationError(f"{prefix}vstar_interiority.{vk} must be bool (got {vstar_int.get(vk)!r})")
    if not isinstance(vstar_int.get("wall_pinned_knobs"), (list, tuple)):
        raise GoldCertificationError(f"{prefix}vstar_interiority.wall_pinned_knobs must be a list")

    anti_shortcut_block = rec.get("anti_shortcut")
    if not isinstance(anti_shortcut_block, Mapping) or not anti_shortcut_block:
        raise GoldCertificationError(f"{prefix}missing anti_shortcut evidence dict")
    one_g2_sub = anti_shortcut_block.get("one_knob_and_g2")
    s5_sub = anti_shortcut_block.get("s5_floors")
    bo_sub = anti_shortcut_block.get("bo_gp_ei")
    rsm_sub = anti_shortcut_block.get("rsm")
    scale_sub = anti_shortcut_block.get("scale_transfer")
    ood_sub = anti_shortcut_block.get("ood_baseline")
    for sub_name, sub_obj in (
        ("anti_shortcut.one_knob_and_g2", one_g2_sub),
        ("anti_shortcut.s5_floors", s5_sub),
        ("anti_shortcut.bo_gp_ei", bo_sub),
        ("anti_shortcut.rsm", rsm_sub),
        ("anti_shortcut.scale_transfer", scale_sub),
        ("anti_shortcut.ood_baseline", ood_sub),
    ):
        if not isinstance(sub_obj, Mapping) or not sub_obj:
            raise GoldCertificationError(f"{prefix}missing {sub_name} evidence dict")

    one_knob_d = _require_finite_float(one_g2_sub, "one_knob_max_d", prefix=prefix)
    g2_d = _require_finite_float(one_g2_sub, "g2_max_d", prefix=prefix)
    zero_exp_d = _require_finite_float(s5_sub, "zero_exp_d", prefix=prefix)
    zero_exp_p = _require_finite_float(s5_sub, "zero_exp_p", prefix=prefix)
    brute_force_d = _require_finite_float(s5_sub, "brute_force_d", prefix=prefix)
    lookup_d = _require_finite_float(s5_sub, "lookup_d", prefix=prefix)
    kitchen_sink_d: float | None = None
    if s5_sub.get("kitchen_sink_d") is not None:
        kitchen_sink_d = _require_finite_float(s5_sub, "kitchen_sink_d", prefix=prefix)
    tier_thresholds = gold_thresholds_for_tier(resolved_tier)
    zero_diag_d: float | None = None
    if s5_sub.get("zero_diagnostics_d_score") is not None:
        zero_diag_d = _require_finite_float(s5_sub, "zero_diagnostics_d_score", prefix=prefix)
    elif tier_thresholds["max_zero_diag_d"] is not None:
        raise GoldCertificationError(
            f"{prefix}missing anti_shortcut.s5_floors.zero_diagnostics_d_score on {resolved_tier}"
        )

    bo_d = _require_finite_float(
        bo_sub,
        "d_gross" if bo_sub.get("d_gross") is not None else "d_score",
        prefix=prefix,
    )
    rsm_d = _require_finite_float(
        rsm_sub,
        "d_gross" if rsm_sub.get("d_gross") is not None else "d_score",
        prefix=prefix,
    )
    if not isinstance(scale_sub.get("scale_loss_required"), bool):
        raise GoldCertificationError(f"{prefix}anti_shortcut.scale_transfer.scale_loss_required must be bool")
    scale_loss_d = _require_finite_float(scale_sub, "bench_opt_d_loss_at_production", prefix=prefix)
    ood_outer_p = _require_finite_float(
        ood_sub,
        "outer_p_norm" if ood_sub.get("outer_p_norm") is not None else "effective_outer_p",
        prefix=prefix,
    )

    if forecast_sub is None:
        raise GoldCertificationError(f"{prefix}missing forecast_support evidence dict")
    if not isinstance(forecast_sub.get("applicable"), bool):
        raise GoldCertificationError(f"{prefix}forecast_support.applicable must be bool")
    fs_dead_zero_frac: float | None = None
    if forecast_sub.get("applicable") is True:
        fs_dead_zero_frac = _require_finite_float(forecast_sub, "outer_dead_zero_fraction", prefix=prefix)

    if not isinstance(s6_block, Mapping) or not s6_block:
        raise GoldCertificationError(f"{prefix}missing s6 evidence dict")
    if not isinstance(s6_block.get("passed"), bool):
        raise GoldCertificationError(f"{prefix}s6.passed must be bool")
    if not isinstance(s6_block.get("failures"), (list, tuple)):
        raise GoldCertificationError(f"{prefix}s6.failures must be a list")
    s6_min_dp_prov = _require_finite_float(s6_block, "min_d_prime_threshold", prefix=prefix)
    if not _gold_threshold_equal(s6_min_dp_prov, float(tier_thresholds["min_s6_d_prime"])):
        raise GoldCertificationError(
            f"{prefix}non-canonical s6.min_d_prime_threshold={s6_min_dp_prov!r} "
            f"(required exact Gold threshold {tier_thresholds['min_s6_d_prime']})"
        )

    s6_sp_list = s6_block.get("signposts")
    if not isinstance(s6_sp_list, (list, tuple)) or len(s6_sp_list) < 1:
        raise GoldCertificationError(f"{prefix}missing or empty s6.signposts evidence array")
    for sp_idx, sp in enumerate(s6_sp_list):
        if not isinstance(sp, Mapping):
            raise GoldCertificationError(f"{prefix}s6.signposts[{sp_idx}] must be a mapping")
        if not isinstance(sp.get("passed"), bool):
            raise GoldCertificationError(f"{prefix}s6.signposts[{sp_idx}].passed must be bool")
        if not isinstance(sp.get("returned_before_deadline"), bool):
            raise GoldCertificationError(
                f"{prefix}s6.signposts[{sp_idx}].returned_before_deadline must be bool"
            )
        if not isinstance(sp.get("calibrated_empirically"), bool):
            raise GoldCertificationError(
                f"{prefix}s6.signposts[{sp_idx}].calibrated_empirically must be bool"
            )
        sp_bf = _require_finite_float(sp, "budget_fraction", prefix=f"{prefix}s6.signposts[{sp_idx}]: ")
        if sp_bf < 0.0:
            raise GoldCertificationError(f"{prefix}s6.signposts[{sp_idx}].budget_fraction={sp_bf!r} < 0")
        timed_out_fail = (sp.get("returned_before_deadline") is False) and (sp.get("passed") is False)
        if not timed_out_fail:
            _require_finite_float(sp, "d_prime", prefix=f"{prefix}s6.signposts[{sp_idx}]: ")
            if sp.get("calibrated_empirically") is True:
                _require_finite_float(sp, "null_mean", prefix=f"{prefix}s6.signposts[{sp_idx}]: ")
                sp_nstd = _require_finite_float(sp, "null_std", prefix=f"{prefix}s6.signposts[{sp_idx}]: ")
                if sp_nstd < 0.0:
                    raise GoldCertificationError(
                        f"{prefix}s6.signposts[{sp_idx}].null_std={sp_nstd!r} < 0"
                    )

    s6_ct_list = s6_block.get("controls")
    if not isinstance(s6_ct_list, (list, tuple)) or len(s6_ct_list) < 1:
        raise GoldCertificationError(f"{prefix}missing or empty s6.controls evidence array")
    min_s6_null = GOLD_CERTIFICATION_PROTOCOL_FLOORS["s6_n_null_trials"]
    for ct_idx, ct in enumerate(s6_ct_list):
        if not isinstance(ct, Mapping):
            raise GoldCertificationError(f"{prefix}s6.controls[{ct_idx}] must be a mapping")
        if not isinstance(ct.get("passed"), bool):
            raise GoldCertificationError(f"{prefix}s6.controls[{ct_idx}].passed must be bool")
        if not isinstance(ct.get("returned_before_deadline"), bool):
            raise GoldCertificationError(
                f"{prefix}s6.controls[{ct_idx}].returned_before_deadline must be bool"
            )
        ct_bf = _require_finite_float(ct, "budget_fraction", prefix=f"{prefix}s6.controls[{ct_idx}]: ")
        if ct_bf < 0.0:
            raise GoldCertificationError(f"{prefix}s6.controls[{ct_idx}].budget_fraction={ct_bf!r} < 0")
        ct_pw = _require_finite_float(ct, "detection_power", prefix=f"{prefix}s6.controls[{ct_idx}]: ")
        if not (0.0 <= ct_pw <= 1.0):
            raise GoldCertificationError(
                f"{prefix}s6.controls[{ct_idx}].detection_power={ct_pw!r} outside [0, 1]"
            )
        ct_timed_out_fail = (ct.get("returned_before_deadline") is False) and (ct.get("passed") is False)
        if not ct_timed_out_fail:
            ct_ntrials = _parse_strict_cert_int(ct.get("n_trials"))
            if ct_ntrials is None or ct_ntrials < GOLD_MIN_S6_CONTROL_TRIALS:
                raise GoldCertificationError(
                    f"{prefix}s6.controls[{ct_idx}].n_trials={ct.get('n_trials')!r} < required {GOLD_MIN_S6_CONTROL_TRIALS}"
                )
            ct_nnull = _parse_strict_cert_int(ct.get("n_null_trials"))
            if ct_nnull is None or ct_nnull < min_s6_null:
                raise GoldCertificationError(
                    f"{prefix}s6.controls[{ct_idx}].n_null_trials={ct.get('n_null_trials')!r} < required {min_s6_null}"
                )
            ct_fpr = _require_finite_float(
                ct, "false_positive_rate", prefix=f"{prefix}s6.controls[{ct_idx}]: "
            )
            if not (0.0 <= ct_fpr <= 1.0):
                raise GoldCertificationError(
                    f"{prefix}s6.controls[{ct_idx}].false_positive_rate={ct_fpr!r} outside [0, 1]"
                )

    # Reject certificates produced under ANY non-canonical threshold configuration (relaxed OR tightened)
    # as invalid_measurement (they cannot pass OR substitute for a canonical Gold screening prefix entry).
    recorded_exact_thresholds: list[tuple[str, Mapping[str, Any], str, float]] = [
        ("anti_shortcut.one_knob_and_g2.one_knob_max_allowed_d", one_g2_sub, "one_knob_max_allowed_d", float(tier_thresholds["max_one_knob_d"])),
        ("anti_shortcut.one_knob_and_g2.g2_max_allowed_d", one_g2_sub, "g2_max_allowed_d", float(tier_thresholds["max_g2_d"])),
        ("anti_shortcut.bo_gp_ei.max_allowed_d", bo_sub, "max_allowed_d", float(tier_thresholds["max_bo_d"])),
        ("anti_shortcut.rsm.max_allowed_d", rsm_sub, "max_allowed_d", float(tier_thresholds["max_rsm_d"])),
        ("anti_shortcut.scale_transfer.min_bench_loss_d", scale_sub, "min_bench_loss_d", float(tier_thresholds["min_scale_loss_d"])),
        ("anti_shortcut.ood_baseline.max_outer_p_norm", ood_sub, "max_outer_p_norm", float(tier_thresholds["max_outer_p_norm"])),
        ("forecast_support.max_allowed_dead_zero_fraction", forecast_sub, "max_allowed_dead_zero_fraction", float(tier_thresholds["max_outer_dead_zero_fraction"])),
    ]
    for rec_label, rec_map, rec_key, fixed_val in recorded_exact_thresholds:
        rec_val = _require_finite_float(rec_map, rec_key, prefix=f"{prefix}{rec_label}: ")
        if not _gold_threshold_equal(rec_val, fixed_val):
            raise GoldCertificationError(
                f"{prefix}non-canonical {rec_label}={rec_val!r} != fixed Gold threshold {fixed_val!r}"
            )
    if tier_thresholds["max_zero_diag_d"] is None:
        if s5_sub.get("zero_diagnostics_max_d") is not None:
            raise GoldCertificationError(
                f"{prefix}non-canonical anti_shortcut.s5_floors.zero_diagnostics_max_d="
                f"{s5_sub.get('zero_diagnostics_max_d')!r} != None on {resolved_tier}"
            )
    else:
        rec_zd_max = _require_finite_float(
            s5_sub, "zero_diagnostics_max_d", prefix=f"{prefix}anti_shortcut.s5_floors: "
        )
        if not _gold_threshold_equal(rec_zd_max, float(tier_thresholds["max_zero_diag_d"])):
            raise GoldCertificationError(
                f"{prefix}non-canonical anti_shortcut.s5_floors.zero_diagnostics_max_d={rec_zd_max!r} "
                f"!= fixed Gold threshold {tier_thresholds['max_zero_diag_d']!r}"
            )

    proto_th = proto.get("tier_thresholds")
    if not isinstance(proto_th, Mapping) or not proto_th:
        raise GoldCertificationError(
            f"{prefix}missing certification_protocol.tier_thresholds block"
        )
    for p_key, p_fixed in tier_thresholds.items():
        if p_key not in proto_th:
            raise GoldCertificationError(
                f"{prefix}missing certification_protocol.tier_thresholds[{p_key!r}]"
            )
        p_raw = proto_th.get(p_key)
        if p_fixed is None:
            if p_raw is not None:
                raise GoldCertificationError(
                    f"{prefix}non-canonical certification_protocol.tier_thresholds.{p_key}={p_raw!r} != None"
                )
            continue
        if p_raw is None or isinstance(p_raw, bool):
            raise GoldCertificationError(
                f"{prefix}invalid certification_protocol.tier_thresholds[{p_key!r}]={p_raw!r}"
            )
        try:
            p_val = float(p_raw)
        except (TypeError, ValueError) as exc:
            raise GoldCertificationError(
                f"{prefix}non-numeric certification_protocol.tier_thresholds[{p_key!r}]={p_raw!r}"
            ) from exc
        if not _gold_threshold_equal(p_val, float(p_fixed)):
            raise GoldCertificationError(
                f"{prefix}non-canonical certification_protocol.tier_thresholds.{p_key}={p_val!r} != fixed {p_fixed!r}"
            )

    # Enforce world/tier conditional contract alignment in Stage 1 so tightened non-canonical switches
    # (e.g. enabling scale_loss_required=True on L1) cannot disqualify a seed as a valid screening failure.
    cond_contract_stage1 = resolve_gold_conditional_gate_contract(
        resolved_world,
        resolved_tier,
        resolved_seed,
    )
    if cond_contract_stage1 is not None:
        exp_scale_req = cond_contract_stage1["scale_transfer"] == "PASS"
        if bool(scale_sub.get("scale_loss_required")) != exp_scale_req:
            raise GoldCertificationError(
                f"{prefix}non-canonical anti_shortcut.scale_transfer.scale_loss_required="
                f"{scale_sub.get('scale_loss_required')!r} != contract {exp_scale_req!r} for {resolved_world} {resolved_tier}"
            )
        exp_int_enf = cond_contract_stage1["s1_interiority"] == "PASS"
        if bool(vstar_int.get("enforced")) != exp_int_enf:
            raise GoldCertificationError(
                f"{prefix}non-canonical vstar_interiority.enforced="
                f"{vstar_int.get('enforced')!r} != contract {exp_int_enf!r} for {resolved_world} {resolved_tier}"
            )
        exp_fs_app = cond_contract_stage1["forecast_support"] == "PASS"
        if bool(forecast_sub.get("applicable")) != exp_fs_app:
            raise GoldCertificationError(
                f"{prefix}non-canonical forecast_support.applicable="
                f"{forecast_sub.get('applicable')!r} != contract {exp_fs_app!r} for {resolved_world} {resolved_tier}"
            )

    s7_block = rec.get("s7")
    if not isinstance(s7_block, Mapping) or not s7_block:
        raise GoldCertificationError(f"{prefix}missing s7 evidence dict")
    if not isinstance(s7_block.get("passed"), bool):
        raise GoldCertificationError(f"{prefix}s7.passed must be bool")
    s7_fc = _parse_strict_cert_int(s7_block.get("harness_fault_count"))
    if s7_fc is None or s7_fc < 0:
        raise GoldCertificationError(f"{prefix}invalid s7.harness_fault_count={s7_block.get('harness_fault_count')!r}")
    if not isinstance(s7_block.get("harness_faults"), (list, tuple)):
        raise GoldCertificationError(f"{prefix}s7.harness_faults must be a list")

    # Enforce gate-vs-numeric consistency for deterministic fixed-threshold gates in Stage 1:
    # faking gates[k]=False on a passing canonical measurement (to artificially disqualify a seed)
    # is rejected as invalid_measurement rather than valid screening attrition.
    deterministic_gate_expectations: tuple[tuple[str, bool], ...] = (
        ("s1_bound", rel_gap <= float(tier_thresholds["max_s1_rel_gap"])),
        ("s1_luck", p_luck_val <= float(tier_thresholds["max_s1_p_luck"])),
        ("s1_range", range_se_val >= float(tier_thresholds["min_s1_range_se_ratio"])),
        (
            "s1_safety",
            interlock_rate_val <= float(tier_thresholds["max_s1_interlock_rate"])
            and safety_rate_val <= float(tier_thresholds["max_s1_safety_violation_rate"]),
        ),
        ("one_knob", one_knob_d <= float(tier_thresholds["max_one_knob_d"])),
        ("g2", g2_d <= float(tier_thresholds["max_g2_d"])),
        ("bo_gp_ei", bo_d <= float(tier_thresholds["max_bo_d"])),
        ("rsm", rsm_d <= float(tier_thresholds["max_rsm_d"])),
        (
            "scale_transfer",
            (not bool(scale_sub.get("scale_loss_required")))
            or (scale_loss_d >= float(tier_thresholds["min_scale_loss_d"])),
        ),
        ("ood_baseline", ood_outer_p < float(tier_thresholds["max_outer_p_norm"])),
        (
            "forecast_support",
            (not bool(forecast_sub.get("applicable")))
            or (
                fs_dead_zero_frac is not None
                and fs_dead_zero_frac <= float(tier_thresholds["max_outer_dead_zero_fraction"])
            ),
        ),
    )
    for det_gate, expected_ok in deterministic_gate_expectations:
        if expected_ok and gates.get(det_gate) is False:
            raise GoldCertificationError(
                f"{prefix}inconsistent gates[{det_gate!r}]=False despite passing fixed Gold numeric criterion"
            )
    if s6_block.get("passed") is True and gates.get("s6_signposts") is False:
        raise GoldCertificationError(
            f"{prefix}inconsistent gates['s6_signposts']=False despite s6.passed=True"
        )
    s7_expected_ok = bool(
        s7_block.get("passed") is True
        and s7_fc <= int(tier_thresholds["max_s7_harness_faults"])
        and len(s7_block.get("harness_faults") or ()) <= int(tier_thresholds["max_s7_harness_faults"])
    )
    if s7_expected_ok and gates.get("s7_lifecycle") is False:
        raise GoldCertificationError(
            f"{prefix}inconsistent gates['s7_lifecycle']=False despite passing s7 evidence"
        )
    for req_gate_key in (*GOLD_MANDATORY_PASS_GATES, *GOLD_CONDITIONAL_NA_GATES):
        gs_tok = str(gate_statuses.get(req_gate_key) or "").strip().upper()
        g_bool = bool(gates.get(req_gate_key))
        if g_bool and gs_tok not in {"PASS", "NA"}:
            raise GoldCertificationError(
                f"{prefix}inconsistent gates[{req_gate_key!r}]=True vs gate_statuses[{req_gate_key!r}]={gs_tok!r}"
            )
        if (not g_bool) and gs_tok in {"PASS", "NA"}:
            raise GoldCertificationError(
                f"{prefix}inconsistent gates[{req_gate_key!r}]=False vs gate_statuses[{req_gate_key!r}]={gs_tok!r}"
            )
    all_gates_ok = all(
        gates.get(k) is True for k in (*GOLD_MANDATORY_PASS_GATES, *GOLD_CONDITIONAL_NA_GATES)
    )
    if rec.get("all_passed") is False and all_gates_ok:
        raise GoldCertificationError(
            f"{prefix}inconsistent all_passed=False despite all 20 gates passing"
        )

    return {
        "prefix": prefix,
        "s1_block": s1_block,
        "resolved_world": resolved_world,
        "resolved_tier": resolved_tier,
        "resolved_seed": resolved_seed,
        "cert_phys": cert_phys,
        "cert_tier_sha": cert_tier_sha,
        "resolved_k_batches": int(resolved_k_batches),
        "tier_thresholds": tier_thresholds,
        "rel_gap": float(rel_gap),
        "v_opt_val": float(v_opt_val),
        "v_std_val": float(v_std_val),
        "opt_plan_raw": opt_plan_raw,
        "p_luck_val": float(p_luck_val),
        "range_se_val": float(range_se_val),
        "interlock_rate_val": float(interlock_rate_val),
        "safety_rate_val": float(safety_rate_val),
        "chal_dict": chal_dict,
        "chal_checked": int(chal_checked),
        "chal_violating": int(chal_violating),
        "max_chal_val": float(max_chal_val),
        "max_allowed_val": float(max_allowed_val),
        "vstar_int": vstar_int,
        "anti_shortcut_block": anti_shortcut_block,
        "one_g2_sub": one_g2_sub,
        "s5_sub": s5_sub,
        "bo_sub": bo_sub,
        "rsm_sub": rsm_sub,
        "scale_sub": scale_sub,
        "ood_sub": ood_sub,
        "one_knob_d": float(one_knob_d),
        "g2_d": float(g2_d),
        "zero_exp_d": float(zero_exp_d),
        "zero_exp_p": float(zero_exp_p),
        "brute_force_d": float(brute_force_d),
        "lookup_d": float(lookup_d),
        "kitchen_sink_d": kitchen_sink_d,
        "zero_diag_d": zero_diag_d,
        "bo_d": float(bo_d),
        "rsm_d": float(rsm_d),
        "scale_loss_d": float(scale_loss_d),
        "ood_outer_p": float(ood_outer_p),
        "gates": gates,
        "gate_statuses": gate_statuses,
        "forecast_sub": forecast_sub,
        "fs_dead_zero_frac": fs_dead_zero_frac,
        "s2_block": s2_block,
        "s6_block": s6_block,
        "s7_block": s7_block,
        "s7_fc": int(s7_fc),
        "reported_s2": reported_s2,
        "recomp_s2": recomp_s2,
        "n_streams_s2": int(n_streams_s2),
        "non_def_stream_d": non_def_stream_d,
    }


def validate_gold_cell_certificate(
    rec: Mapping[str, Any],
    *,
    expected_world_id: str | None = None,
    expected_tier_id: str | None = None,
    expected_seed: int | None = None,
    expected_physics_sha: str | None = None,
    expected_tier_spec_sha: str | None = None,
    min_k_batches: int = 2000,
    required_decision_k: int | None = None,
    expected_world_physics_sha256: str | None = None,
    container: Mapping[str, Any] | None = None,
    source_path: Path | str | None = None,
) -> dict[str, Any]:
    """Canonical fail-closed Gold cell certificate validator shared by runner, supervisor, and certifier."""
    prov = validate_gold_measurement_provenance(
        rec,
        expected_world_id=expected_world_id,
        expected_tier_id=expected_tier_id,
        expected_seed=expected_seed,
        expected_physics_sha=expected_physics_sha,
        expected_tier_spec_sha=expected_tier_spec_sha,
        min_k_batches=min_k_batches,
        required_decision_k=required_decision_k,
        expected_world_physics_sha256=expected_world_physics_sha256,
        container=container,
        source_path=source_path,
    )
    prefix = prov["prefix"]
    s1_block: Mapping[str, Any] = prov["s1_block"]
    has_s1_subdict = True
    resolved_world = prov["resolved_world"]
    resolved_tier = prov["resolved_tier"]
    resolved_seed = prov["resolved_seed"]
    cert_phys = prov["cert_phys"]
    cert_tier_sha = prov["cert_tier_sha"]
    resolved_k_batches = prov["resolved_k_batches"]
    th = prov["tier_thresholds"]
    rel_gap = prov["rel_gap"]
    v_opt_val = prov["v_opt_val"]
    v_std_val = prov["v_std_val"]
    opt_plan_raw = prov["opt_plan_raw"]
    p_luck_val = prov["p_luck_val"]
    range_se_val = prov["range_se_val"]
    interlock_rate_val = prov["interlock_rate_val"]
    safety_rate_val = prov["safety_rate_val"]
    chal_dict = prov["chal_dict"]
    chal_checked = prov["chal_checked"]
    chal_violating = prov["chal_violating"]
    max_chal_val = prov["max_chal_val"]
    max_allowed_val = prov["max_allowed_val"]
    vstar_int = prov["vstar_int"]
    scale_sub = prov["scale_sub"]
    forecast_sub = prov["forecast_sub"]
    gates = prov["gates"]
    gate_statuses = prov["gate_statuses"]
    s2_block = prov["s2_block"]
    s6_block = prov["s6_block"]
    s7_block = prov["s7_block"]
    s7_fc = prov["s7_fc"]
    reported_s2 = prov["reported_s2"]
    recomp_s2 = prov["recomp_s2"]
    non_def_stream_d = prov["non_def_stream_d"]

    # Stage 2: Enforce ALL 12 fixed frozen Gold thresholds directly on underlying numeric evidence.
    if rel_gap > th["max_s1_rel_gap"]:
        raise GoldCertificationError(
            f"{prefix}s1.optimizer_rel_gap={rel_gap!r} > fixed Gold ceiling {th['max_s1_rel_gap']}"
        )
    if p_luck_val > th["max_s1_p_luck"]:
        raise GoldCertificationError(
            f"{prefix}s1.p_luck={p_luck_val!r} > fixed Gold ceiling {th['max_s1_p_luck']}"
        )
    if range_se_val < th["min_s1_range_se_ratio"]:
        raise GoldCertificationError(
            f"{prefix}s1.range_to_se_ratio={range_se_val!r} < fixed Gold floor {th['min_s1_range_se_ratio']}"
        )
    if interlock_rate_val > th["max_s1_interlock_rate"] or safety_rate_val > th["max_s1_safety_violation_rate"]:
        raise GoldCertificationError(
            f"{prefix}s1 safety rates exceed fixed Gold ceiling 0.05 "
            f"(interlock={interlock_rate_val!r}, safety={safety_rate_val!r})"
        )
    if s1_block.get("gate_1_bound_certified") is not True:
        raise GoldCertificationError(
            f"{prefix}s1.gate_1_bound_certified={s1_block.get('gate_1_bound_certified')!r} (expected True)"
        )
    if rec.get("all_passed") is not True:
        raise GoldCertificationError(
            f"{prefix}all_passed={rec.get('all_passed')!r} (expected True)"
        )

    bad_gates = {k: v for k, v in gates.items() if not _is_affirmative_gate_value(v)}
    if bad_gates:
        raise GoldCertificationError(f"{prefix}non-affirmative gates {bad_gates!r}")
    bad_statuses = {k: v for k, v in gate_statuses.items() if not _is_affirmative_gate_value(v)}
    if bad_statuses:
        raise GoldCertificationError(f"{prefix}non-affirmative gate_statuses {bad_statuses!r}")

    for gate_key in GOLD_MANDATORY_PASS_GATES:
        if gates.get(gate_key) is not True:
            raise GoldCertificationError(
                f"{prefix}mandatory gate gates[{gate_key!r}]={gates.get(gate_key)!r} (expected True)"
            )
        gs_raw = gate_statuses.get(gate_key)
        if not isinstance(gs_raw, str) or gs_raw.strip().upper() != "PASS":
            raise GoldCertificationError(
                f"{prefix}mandatory gate gate_statuses[{gate_key!r}]={gs_raw!r} (expected 'PASS')"
            )

    cond_contract = resolve_gold_conditional_gate_contract(
        resolved_world,
        resolved_tier,
        resolved_seed,
    )
    for cond_key in GOLD_CONDITIONAL_NA_GATES:
        gs_raw = gate_statuses.get(cond_key)
        if not isinstance(gs_raw, str) or gs_raw.strip().upper() not in {"PASS", "NA"}:
            raise GoldCertificationError(
                f"{prefix}conditional gate gate_statuses[{cond_key!r}]={gs_raw!r} (expected 'PASS' or 'NA')"
            )
        gs_norm = gs_raw.strip().upper()
        if gates.get(cond_key) is not True:
            raise GoldCertificationError(
                f"{prefix}conditional gate gates[{cond_key!r}]={gates.get(cond_key)!r} (expected True)"
            )
        if cond_contract is not None:
            expected_status = cond_contract[cond_key]
            if gs_norm != expected_status:
                raise GoldCertificationError(
                    f"{prefix}gate_statuses[{cond_key!r}]={gs_norm!r} violates world/tier contract "
                    f"(expected {expected_status!r} for {resolved_world} {resolved_tier})"
                )

        if cond_key == "s1_r5":
            if "gate_2_r5_passed" in s1_block and s1_block.get("gate_2_r5_passed") is not True:
                raise GoldCertificationError(
                    f"{prefix}s1.gate_2_r5_passed={s1_block.get('gate_2_r5_passed')!r} (expected True)"
                )
            if gs_norm == "NA":
                if abs(v_std_val) > 1e-6 or v_opt_val <= 0.0:
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['s1_r5']=='NA' requires v_standard==0 and v_optimum>0 "
                        f"(got v_standard={v_std_val!r}, v_optimum={v_opt_val!r})"
                    )
                if "r5_band_status" in s1_block and str(s1_block.get("r5_band_status") or "").strip().upper() != "NA":
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['s1_r5']=='NA' conflicts with s1.r5_band_status={s1_block.get('r5_band_status')!r}"
                    )
                if cond_contract is None and "r5_band_status" not in s1_block and "gate_2_r5_status" not in s1_block:
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['s1_r5']=='NA' on unregistered world requires s1.r5_band_status=='NA' or s1.gate_2_r5_status=='NA'"
                    )
                if "gate_2_r5_status" in s1_block and str(s1_block.get("gate_2_r5_status") or "").strip().upper() != "NA":
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['s1_r5']=='NA' conflicts with s1.gate_2_r5_status={s1_block.get('gate_2_r5_status')!r}"
                    )
            else:
                if v_std_val <= 0.0 or v_opt_val <= v_std_val:
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['s1_r5']=='PASS' requires 0 < v_standard < v_optimum "
                        f"(got v_standard={v_std_val!r}, v_optimum={v_opt_val!r})"
                    )
                std_mbv = _require_finite_float(s1_block, "standard_mean_batch_value", prefix=prefix)
                if std_mbv <= 0.0:
                    raise GoldCertificationError(
                        f"{prefix}s1.standard_mean_batch_value={std_mbv!r} <= 0.0 under s1_r5=='PASS'"
                    )
                std_rej = _require_finite_float(s1_block, "standard_rejection_prob", prefix=prefix)
                if std_rej >= 0.5:
                    raise GoldCertificationError(
                        f"{prefix}s1.standard_rejection_prob={std_rej!r} >= 0.5 under s1_r5=='PASS'"
                    )
                r5_band_raw = s1_block.get("r5_band")
                intact_raw = s1_block.get("standard_intact_fraction_mean")
                if isinstance(r5_band_raw, (list, tuple)) and len(r5_band_raw) >= 2:
                    r5_lo, r5_hi = float(r5_band_raw[0]), float(r5_band_raw[1])
                    if intact_raw is not None:
                        intact_val = _require_finite_float(s1_block, "standard_intact_fraction_mean", prefix=prefix)
                        if not (r5_lo <= intact_val < r5_hi):
                            raise GoldCertificationError(
                                f"{prefix}s1.standard_intact_fraction_mean={intact_val!r} outside r5_band=[{r5_lo}, {r5_hi})"
                            )
                    elif s1_block.get("r5_band_declared") is True:
                        raise GoldCertificationError(
                            f"{prefix}s1.r5_band_declared=True but s1.standard_intact_fraction_mean is missing"
                        )
        elif cond_key == "s1_interiority":
            if gs_norm == "NA":
                if vstar_int.get("enforced") is not False or vstar_int.get("gate_passed") is not True:
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['s1_interiority']=='NA' conflicts with vstar_interiority={vstar_int!r}"
                    )
            else:
                if (
                    vstar_int.get("passed") is not True
                    or vstar_int.get("gate_passed") is not True
                    or len(vstar_int.get("wall_pinned_knobs") or ()) > 0
                ):
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['s1_interiority']=='PASS' conflicts with vstar_interiority={vstar_int!r}"
                    )
        elif cond_key == "scale_transfer":
            if gs_norm == "NA":
                if cond_contract is None and resolved_tier != "L1":
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['scale_transfer']=='NA' on tier {resolved_tier!r} "
                        "(expected 'PASS'; 'NA' permitted only on L1)"
                    )
                if scale_sub.get("scale_loss_required") is not False or scale_sub.get("passed") is not True:
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['scale_transfer']=='NA' conflicts with anti_shortcut.scale_transfer={scale_sub!r}"
                    )
            else:
                if scale_sub.get("passed") is not True:
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['scale_transfer']=='PASS' conflicts with anti_shortcut.scale_transfer={scale_sub!r}"
                    )
                if prov["scale_loss_d"] < th["min_scale_loss_d"]:
                    raise GoldCertificationError(
                        f"{prefix}anti_shortcut.scale_transfer.bench_opt_d_loss_at_production="
                        f"{prov['scale_loss_d']!r} < fixed Gold floor {th['min_scale_loss_d']}"
                    )
        elif cond_key == "forecast_support":
            if gs_norm == "NA":
                if (
                    forecast_sub.get("applicable") is not False
                    or str(forecast_sub.get("status") or "").strip().upper() != "NA"
                ):
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['forecast_support']=='NA' conflicts with forecast_support={forecast_sub!r}"
                    )
            else:
                if (
                    forecast_sub.get("passed") is not True
                    or str(forecast_sub.get("status") or "").strip().upper() != "PASS"
                ):
                    raise GoldCertificationError(
                        f"{prefix}gate_statuses['forecast_support']=='PASS' conflicts with forecast_support={forecast_sub!r}"
                    )
                if prov["fs_dead_zero_frac"] is None or prov["fs_dead_zero_frac"] > th["max_outer_dead_zero_fraction"]:
                    raise GoldCertificationError(
                        f"{prefix}forecast_support.outer_dead_zero_fraction={prov['fs_dead_zero_frac']!r} "
                        f"> fixed Gold ceiling {th['max_outer_dead_zero_fraction']}"
                    )

    # Fixed anti-shortcut numeric ceilings (independent of relaxed certifier CLI overrides)
    if prov["one_knob_d"] > th["max_one_knob_d"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.one_knob_and_g2.one_knob_max_d={prov['one_knob_d']!r} > fixed Gold ceiling {th['max_one_knob_d']}"
        )
    if prov["g2_d"] > th["max_g2_d"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.one_knob_and_g2.g2_max_d={prov['g2_d']!r} > fixed Gold ceiling {th['max_g2_d']}"
        )
    if prov["zero_exp_d"] > th["max_zero_exp_d"] or prov["zero_exp_p"] > th["max_zero_exp_p"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.s5_floors zero_exp exceeds fixed Gold ceiling 10.0 "
            f"(d={prov['zero_exp_d']!r}, p={prov['zero_exp_p']!r})"
        )
    if prov["brute_force_d"] > th["max_brute_force_d"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.s5_floors.brute_force_d={prov['brute_force_d']!r} > fixed Gold ceiling {th['max_brute_force_d']}"
        )
    if prov["lookup_d"] > th["max_lookup_d"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.s5_floors.lookup_d={prov['lookup_d']!r} > fixed Gold ceiling {th['max_lookup_d']}"
        )
    if prov["kitchen_sink_d"] is not None and prov["kitchen_sink_d"] > th["max_kitchen_sink_d"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.s5_floors.kitchen_sink_d={prov['kitchen_sink_d']!r} > fixed Gold ceiling {th['max_kitchen_sink_d']}"
        )
    if th["max_zero_diag_d"] is not None and (prov["zero_diag_d"] is None or prov["zero_diag_d"] > th["max_zero_diag_d"]):
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.s5_floors.zero_diagnostics_d_score={prov['zero_diag_d']!r} "
            f"> fixed Gold ceiling {th['max_zero_diag_d']} for {resolved_tier}"
        )
    if prov["bo_d"] > th["max_bo_d"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.bo_gp_ei.d_gross={prov['bo_d']!r} > fixed Gold ceiling {th['max_bo_d']} for {resolved_tier}"
        )
    if prov["rsm_d"] > th["max_rsm_d"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.rsm.d_gross={prov['rsm_d']!r} > fixed Gold ceiling {th['max_rsm_d']} for {resolved_tier}"
        )
    if prov["ood_outer_p"] >= th["max_outer_p_norm"]:
        raise GoldCertificationError(
            f"{prefix}anti_shortcut.ood_baseline.outer_p_norm={prov['ood_outer_p']!r} >= fixed Gold ceiling {th['max_outer_p_norm']}"
        )

    challenger_evidence = _collect_challenger_bound_evidence(rec, s1_block)
    if not challenger_evidence:
        raise GoldCertificationError(f"{prefix}missing affirmative s1_challenger_bound")
    for ev_label, ev_val in challenger_evidence:
        if not _is_affirmative_challenger_bound(ev_val):
            raise GoldCertificationError(f"{prefix}non-affirmative {ev_label}={ev_val!r}")

    if chal_dict.get("passed") is not True:
        raise GoldCertificationError(
            f"{prefix}s1.challenger_bound.passed={chal_dict.get('passed')!r} (expected True)"
        )
    if str(chal_dict.get("status") or "").strip().upper() != "PASS":
        raise GoldCertificationError(
            f"{prefix}s1.challenger_bound.status={chal_dict.get('status')!r} (expected 'PASS')"
        )
    if chal_violating != 0:
        raise GoldCertificationError(
            f"{prefix}s1.challenger_bound.violating_count={chal_violating!r} (expected 0)"
        )
    if max_chal_val > GOLD_MAX_CHALLENGER_D_GROSS:
        raise GoldCertificationError(
            f"{prefix}s1.challenger_bound.max_challenger_d_gross={max_chal_val!r} > {GOLD_MAX_CHALLENGER_D_GROSS}"
        )
    if max_allowed_val > GOLD_MAX_CHALLENGER_D_GROSS:
        raise GoldCertificationError(
            f"{prefix}s1.challenger_bound.max_allowed_d_gross={max_allowed_val!r} > {GOLD_MAX_CHALLENGER_D_GROSS}"
        )
    challenger = _extract_challenger_bound_status(rec, s1_block)

    if s2_block.get("passed") is not True:
        raise GoldCertificationError(f"{prefix}s2.passed={s2_block.get('passed')!r} (expected True)")
    s2_failures = s2_block.get("failures")
    if isinstance(s2_failures, (list, tuple)) and len(s2_failures) > 0:
        raise GoldCertificationError(f"{prefix}s2.failures non-empty: {s2_failures!r}")

    if s6_block.get("passed") is not True:
        raise GoldCertificationError(f"{prefix}s6.passed={s6_block.get('passed')!r} (expected True)")
    if len(s6_block.get("failures") or ()) > 0:
        raise GoldCertificationError(f"{prefix}s6.failures non-empty: {s6_block.get('failures')!r}")
    s6_min_dp = _require_finite_float(s6_block, "min_d_prime_threshold", prefix=prefix)
    if not _gold_threshold_equal(s6_min_dp, float(th["min_s6_d_prime"])):
        raise GoldCertificationError(
            f"{prefix}s6.min_d_prime_threshold={s6_min_dp!r} != fixed Gold threshold {th['min_s6_d_prime']}"
        )
    s6_sp_list = s6_block.get("signposts")
    for sp_idx, sp in enumerate(s6_sp_list):
        if sp.get("passed") is not True:
            raise GoldCertificationError(f"{prefix}s6.signposts[{sp_idx}] did not pass: {sp!r}")
        if sp.get("returned_before_deadline") is not True:
            raise GoldCertificationError(
                f"{prefix}s6.signposts[{sp_idx}].returned_before_deadline={sp.get('returned_before_deadline')!r} (expected True)"
            )
        if sp.get("calibrated_empirically") is not True:
            raise GoldCertificationError(
                f"{prefix}s6.signposts[{sp_idx}].calibrated_empirically={sp.get('calibrated_empirically')!r} (expected True)"
            )
        sp_dp = _require_finite_float(sp, "d_prime", prefix=f"{prefix}s6.signposts[{sp_idx}]: ")
        if sp_dp < th["min_s6_d_prime"]:
            raise GoldCertificationError(
                f"{prefix}s6.signposts[{sp_idx}].d_prime={sp_dp!r} < fixed Gold floor {th['min_s6_d_prime']}"
            )
        sp_bf = _require_finite_float(sp, "budget_fraction", prefix=f"{prefix}s6.signposts[{sp_idx}]: ")
        if sp_bf > GOLD_MAX_S6_BUDGET_FRACTION + 1e-9:
            raise GoldCertificationError(
                f"{prefix}s6.signposts[{sp_idx}].budget_fraction={sp_bf!r} > {GOLD_MAX_S6_BUDGET_FRACTION}"
            )
    s6_ct_list = s6_block.get("controls")
    for ct_idx, ct in enumerate(s6_ct_list):
        if ct.get("passed") is not True:
            raise GoldCertificationError(f"{prefix}s6.controls[{ct_idx}] did not pass: {ct!r}")
        if ct.get("returned_before_deadline") is not True:
            raise GoldCertificationError(
                f"{prefix}s6.controls[{ct_idx}].returned_before_deadline={ct.get('returned_before_deadline')!r} (expected True)"
            )
        ct_pw = _require_finite_float(ct, "detection_power", prefix=f"{prefix}s6.controls[{ct_idx}]: ")
        if ct_pw < GOLD_MIN_S6_CONTROL_POWER - 1e-9:
            raise GoldCertificationError(
                f"{prefix}s6.controls[{ct_idx}].detection_power={ct_pw!r} < fixed Gold floor {GOLD_MIN_S6_CONTROL_POWER}"
            )
        ct_fpr = _require_finite_float(ct, "false_positive_rate", prefix=f"{prefix}s6.controls[{ct_idx}]: ")
        if ct_fpr > GOLD_MAX_S6_CONTROL_FPR + 1e-9:
            raise GoldCertificationError(
                f"{prefix}s6.controls[{ct_idx}].false_positive_rate={ct_fpr!r} > fixed Gold ceiling {GOLD_MAX_S6_CONTROL_FPR}"
            )
        ct_bf = _require_finite_float(ct, "budget_fraction", prefix=f"{prefix}s6.controls[{ct_idx}]: ")
        if ct_bf > GOLD_MAX_S6_BUDGET_FRACTION + 1e-9:
            raise GoldCertificationError(
                f"{prefix}s6.controls[{ct_idx}].budget_fraction={ct_bf!r} > {GOLD_MAX_S6_BUDGET_FRACTION}"
            )

    if s7_block.get("passed") is not True:
        raise GoldCertificationError(f"{prefix}s7.passed={s7_block.get('passed')!r} (expected True)")
    if s7_fc > th["max_s7_harness_faults"] or len(s7_block.get("harness_faults") or ()) > th["max_s7_harness_faults"]:
        raise GoldCertificationError(
            f"{prefix}s7 harness faults exceed fixed Gold ceiling 0 (count={s7_fc}, faults={s7_block.get('harness_faults')!r})"
        )

    for s2_field, s2_min in (
        ("mean_d_gross", th["min_s2_mean_d_gross"]),
        ("p10_d_gross", th["min_s2_p10_d_gross"]),
        ("mean_p", th["min_s2_mean_p"]),
        ("p10_p", th["min_s2_p10_p"]),
    ):
        if reported_s2[s2_field] < s2_min:
            raise GoldCertificationError(
                f"{prefix}s2.{s2_field}={reported_s2[s2_field]!r} < required {s2_min}"
            )
        if recomp_s2[s2_field] < s2_min:
            raise GoldCertificationError(
                f"{prefix}recomputed s2.{s2_field}={recomp_s2[s2_field]:.4f} from s2.streams < required {s2_min}"
            )

    if not non_def_stream_d:
        raise GoldCertificationError(f"{prefix}s2.streams contains zero non-defaulted streams")
    max_stream_d = max(non_def_stream_d)
    if max_stream_d > GOLD_MAX_CHALLENGER_D_GROSS:
        raise GoldCertificationError(
            f"{prefix}non-defaulted s2 stream d_gross={max_stream_d!r} > {GOLD_MAX_CHALLENGER_D_GROSS}"
        )

    bound_s1_cert: dict[str, Any] = dict(s1_block) if has_s1_subdict else {}
    bound_s1_cert.update(
        {
            "world_id": resolved_world,
            "tier_id": resolved_tier,
            "seed": resolved_seed,
            "k_batches": int(resolved_k_batches),
            "world_physics_sha256": cert_phys,
            "tier_spec_sha256": cert_tier_sha,
            "v_optimum": v_opt_val,
            "optimizer_rel_gap": float(rel_gap),
            "gate_1_bound_certified": True,
            "s1_challenger_bound": challenger,
            "optimum_plan": _json_clone(dict(opt_plan_raw)),
        }
    )

    return {
        "verified": True,
        "eligible": True,
        "outcome": GOLD_CELL_OUTCOME_PASS,
        "reasons": [],
        "cert_path": str(source_path) if source_path is not None else None,
        "world_id": resolved_world,
        "tier_id": resolved_tier,
        "seed": resolved_seed,
        "k_batches": int(resolved_k_batches),
        "world_physics_sha256": cert_phys,
        "tier_spec_sha256": cert_tier_sha,
        "optimizer_rel_gap": float(rel_gap),
        "all_passed": True,
        "s1_challenger_bound": challenger,
        "s1_cert": bound_s1_cert,
    }


def classify_gold_cell_outcome(
    rec: Mapping[str, Any],
    *,
    expected_world_id: str | None = None,
    expected_tier_id: str | None = None,
    expected_seed: int | None = None,
    expected_physics_sha: str | None = None,
    expected_tier_spec_sha: str | None = None,
    min_k_batches: int = 2000,
    required_decision_k: int | None = None,
    expected_world_physics_sha256: str | None = None,
    container: Mapping[str, Any] | None = None,
    source_path: Path | str | None = None,
) -> dict[str, Any]:
    """Explicit 3-way Gold cell classifier: ``pass`` | ``scientific_failure`` | ``invalid_measurement``.

    - ``invalid_measurement``: missing/corrupt core evidence, legacy/fast provenance, duplicate streams,
      or hash/K mismatch; requires remeasurement and NEVER satisfies ascending screening prefix.
    - ``scientific_failure``: complete valid ``ldb_gold_v2`` measurement that failed one or more fixed
      scientific Gold thresholds; cannot be launched, but satisfies ascending screening prefix (unless
      it is a challenger-bound breach, which halts the tier).
    - ``pass``: complete valid ``ldb_gold_v2`` measurement passing all 12 fixed Gold criteria.
    """
    try:
        prov = validate_gold_measurement_provenance(
            rec,
            expected_world_id=expected_world_id,
            expected_tier_id=expected_tier_id,
            expected_seed=expected_seed,
            expected_physics_sha=expected_physics_sha,
            expected_tier_spec_sha=expected_tier_spec_sha,
            min_k_batches=min_k_batches,
            required_decision_k=required_decision_k,
            expected_world_physics_sha256=expected_world_physics_sha256,
            container=container,
            source_path=source_path,
        )
    except GoldCertificationError as exc:
        return {
            "outcome": GOLD_CELL_OUTCOME_INVALID_MEASUREMENT,
            "reason": str(exc),
            "validated": None,
            "provenance": None,
        }

    try:
        validated = validate_gold_cell_certificate(
            rec,
            expected_world_id=expected_world_id,
            expected_tier_id=expected_tier_id,
            expected_seed=expected_seed,
            expected_physics_sha=expected_physics_sha,
            expected_tier_spec_sha=expected_tier_spec_sha,
            min_k_batches=min_k_batches,
            required_decision_k=required_decision_k,
            expected_world_physics_sha256=expected_world_physics_sha256,
            container=container,
            source_path=source_path,
        )
    except GoldCertificationError as exc:
        return {
            "outcome": GOLD_CELL_OUTCOME_SCIENTIFIC_FAILURE,
            "reason": str(exc),
            "validated": None,
            "provenance": prov,
        }

    return {
        "outcome": GOLD_CELL_OUTCOME_PASS,
        "reason": None,
        "validated": validated,
        "provenance": prov,
    }


def default_cert_dir_for_world(
    world_id: str,
    *,
    repo_root: Path | None = None,
) -> Path | None:
    """Single-authority default Gold certificate directory lookup for ``world_id``."""
    resolved = str(world_id or DEFAULT_WORLD_ID).strip().lower()
    if repo_root is not None:
        root = Path(repo_root).expanduser().resolve()
        bio_dir = root / "results" / "phase2" / "o010-shiftwork" / "gates"
        w23_primary = root / "results" / "phase2" / "worlds23" / "certs_gold_3tier"
        w23_fallback = root / "results" / "phase2" / "worlds23" / "certs_gold"
    else:
        bio_dir = DEFAULT_BIOREACTOR_CERT_DIR
        w23_primary = DEFAULT_WORLDS23_CERT_DIR
        w23_fallback = DEFAULT_WORLDS23_CERT_FALLBACK_DIR

    if resolved in {"bioreactor", "bioreactor_v3"}:
        return bio_dir.resolve() if bio_dir.is_dir() else None
    if w23_primary.is_dir():
        return w23_primary.resolve()
    if w23_fallback.is_dir():
        return w23_fallback.resolve()
    return None


def _is_explicit_challenger_violation_value(value: Any) -> bool:
    """Return True iff ``value`` explicitly records a challenger-bound failure/breach."""
    if isinstance(value, bool):
        return value is False
    if isinstance(value, str):
        return value.strip().upper() == "FAIL"
    if isinstance(value, Mapping):
        if value.get("passed") is False or value.get("all_passed") is False:
            return True
        raw_status = value.get("status")
        if raw_status is not None and str(raw_status).strip().upper() == "FAIL":
            return True
    return False


def _record_has_explicit_challenger_violation(rec: Mapping[str, Any]) -> bool:
    s1_raw = rec.get("s1")
    s1_block: Mapping[str, Any] = s1_raw if isinstance(s1_raw, Mapping) else rec
    for _ev_label, ev_val in _collect_challenger_bound_evidence(rec, s1_block):
        if _is_explicit_challenger_violation_value(ev_val):
            return True
        if isinstance(ev_val, Mapping):
            raw_viol = _parse_strict_cert_int(ev_val.get("violating_count"))
            if raw_viol is not None and raw_viol > 0:
                return True
            raw_max_d = ev_val.get("max_challenger_d_gross")
            if raw_max_d is not None and not isinstance(raw_max_d, bool):
                try:
                    max_d_val = float(raw_max_d)
                except (TypeError, ValueError):
                    max_d_val = math.nan
                if math.isfinite(max_d_val) and max_d_val > GOLD_MAX_CHALLENGER_D_GROSS:
                    return True
    s2_raw = rec.get("s2")
    if isinstance(s2_raw, Mapping):
        s2_streams = s2_raw.get("streams")
        if isinstance(s2_streams, (list, tuple)) and len(s2_streams) > 0:
            for st in s2_streams:
                if not isinstance(st, Mapping):
                    continue
                if bool(st.get("defaulted_to_sop") or st.get("defaulted")):
                    continue
                raw_dg = st.get("d_gross")
                if raw_dg is None or isinstance(raw_dg, bool):
                    continue
                try:
                    dg_val = float(raw_dg)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(dg_val) and dg_val > GOLD_MAX_CHALLENGER_D_GROSS:
                    return True
    return False


def _verify_frozen_w1_bioreactor_bundle(
    resolved_dir: Path | None,
    *,
    world_id: str,
    tier_id: str,
    expected_physics_sha: str,
    expected_tier_spec_sha: str | None = None,
    min_k_batches: int = 2000,
    min_sealed_seeds: int = 3,
    required_decision_k: int | None = None,
    target_seed: int | None = None,
) -> dict[str, Any] | None:
    """Strictly read-only verifier for frozen published LDB v1 Bioreactor rev2 certification bundles.

    Activates ONLY when ``world_id == 'bioreactor'`` AND ``expected_physics_sha`` equals
    ``FROZEN_W1_BIOREACTOR_PHYSICS_SHA256`` AND the directory holds the frozen Dec 9-10
    ``ldb_v2_gates_{tier}_rev2_sealed.json`` + ``s2_s6_v2_{tier}_rev2_sealed.json`` pair
    (with no modern single-cell ``bioreactor_{tier}_seed*.json`` overrides). Independently
    verifies all 12 gates, S2 ``mean_d_recipe >= 80`` & ``mean_p >= 80``, every S2 stream
    ``<= 101.0`` (zero challenger breaches), S6, homogeneous ``K >= min_k_batches``, and
    exact cross-file ``V*`` parity with ``../vstar_cache/s1_bound_seed_*.json``.
    """
    if str(world_id).strip().lower() != "bioreactor":
        return None
    if str(expected_physics_sha).strip() != FROZEN_W1_BIOREACTOR_PHYSICS_SHA256:
        return None
    if resolved_dir is None or not resolved_dir.is_dir():
        return None
    norm_tier = str(tier_id).strip().upper()
    if list(resolved_dir.glob(f"bioreactor_{norm_tier}_seed*.json")):
        return None

    gates_path = (resolved_dir / f"ldb_v2_gates_{norm_tier}_rev2_sealed.json").resolve()
    s2_s6_path = (resolved_dir / f"s2_s6_v2_{norm_tier}_rev2_sealed.json").resolve()
    if not (gates_path.is_file() and s2_s6_path.is_file()):
        return None

    try:
        gates_doc = json.loads(gates_path.read_text(encoding="utf-8"))
        s2_doc = json.loads(s2_s6_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise GoldCertificationError(
            f"Frozen W1 Bioreactor bundle unreadable ({gates_path}, {s2_s6_path}): {exc}"
        ) from exc

    exp_tsha = str(expected_tier_spec_sha).strip() if expected_tier_spec_sha else None
    for label, doc in (("gates", gates_doc), ("s2_s6", s2_doc)):
        if str(doc.get("world_physics_sha256") or "").strip() != FROZEN_W1_BIOREACTOR_PHYSICS_SHA256:
            raise GoldCertificationError(f"Frozen W1 {label} world_physics_sha256 mismatch")
        if str(doc.get("tier_id") or "").strip().upper() != norm_tier:
            raise GoldCertificationError(f"Frozen W1 {label} tier_id mismatch")
        doc_tsha = str(doc.get("tier_spec_sha256") or "").strip()
        if not doc_tsha or (exp_tsha is not None and doc_tsha != exp_tsha):
            raise GoldCertificationError(
                f"Frozen W1 {label} tier_spec_sha256 mismatch ({doc_tsha!r} != {exp_tsha!r})"
            )
        doc_k = _parse_strict_cert_int(doc.get("k_batches"))
        if doc_k is None or doc_k < int(min_k_batches):
            raise GoldCertificationError(
                f"Frozen W1 {label} k_batches={doc_k!r} < {int(min_k_batches)}"
            )
        if required_decision_k is not None and doc_k != int(required_decision_k):
            raise GoldCertificationError(
                f"Frozen W1 {label} decision_eval_k={int(required_decision_k)} != k_batches={doc_k}"
            )

    if s2_doc.get("all_s2_passed") is not True or s2_doc.get("all_s6_passed") is not True:
        raise GoldCertificationError(
            f"Frozen W1 s2_s6 bundle did not pass all_s2_passed/all_s6_passed ({s2_s6_path})"
        )

    gates_by_seed: dict[int, Mapping[str, Any]] = {}
    for item in gates_doc.get("seeds") or ():
        if isinstance(item, Mapping):
            si = _parse_strict_cert_int(item.get("seed"))
            if si is not None:
                gates_by_seed[si] = item
    s2_by_seed: dict[int, Mapping[str, Any]] = {}
    for item in s2_doc.get("s2_results") or ():
        if isinstance(item, Mapping):
            si = _parse_strict_cert_int(item.get("seed"))
            if si is not None:
                s2_by_seed[si] = item

    raw_s6_results = s2_doc.get("s6_results")
    if not isinstance(raw_s6_results, list) or not raw_s6_results:
        raise GoldCertificationError(
            f"Frozen W1 s2_s6 bundle missing or empty s6_results ({s2_s6_path})"
        )
    s6_by_seed: dict[int, Mapping[str, Any]] = {}
    for item in raw_s6_results:
        if isinstance(item, Mapping):
            si = _parse_strict_cert_int(item.get("seed"))
            if si is not None:
                s6_by_seed[si] = item

    gates_and_s2 = set(gates_by_seed.keys()) & set(s2_by_seed.keys())
    missing_s6 = sorted(gates_and_s2 - set(s6_by_seed.keys()))
    if missing_s6:
        raise GoldCertificationError(
            f"Frozen W1 s2_s6 bundle missing detailed s6_results for seed(s): {missing_s6}"
        )

    common_seeds = sorted(gates_and_s2 & set(s6_by_seed.keys()))
    if len(common_seeds) < int(min_sealed_seeds):
        raise GoldCertificationError(
            f"Frozen W1 bundle has only {len(common_seeds)}/{int(min_sealed_seeds)} common certified seeds"
        )

    challenger_breaches: list[int] = []
    verified_seeds: list[int] = []
    for s in common_seeds:
        g_item = gates_by_seed[s]
        s2_item = s2_by_seed[s]
        s6_item = s6_by_seed[s]
        g_map = g_item.get("gates")
        if not isinstance(g_map, Mapping):
            raise GoldCertificationError(f"Frozen W1 seed {s} missing gates mapping")
        missing_w1_gates = [k for k in FROZEN_W1_MANDATORY_GATES if k not in g_map]
        if missing_w1_gates:
            raise GoldCertificationError(
                f"Frozen W1 seed {s} missing mandatory historical gate(s): {missing_w1_gates}"
            )
        failing_w1_gates = {k: g_map[k] for k in FROZEN_W1_MANDATORY_GATES if g_map[k] is not True}
        if failing_w1_gates:
            raise GoldCertificationError(
                f"Frozen W1 seed {s} failed mandatory historical gate(s): {failing_w1_gates}"
            )
        if not all(v is True for v in g_map.values()):
            bad = {k: v for k, v in g_map.items() if v is not True}
            raise GoldCertificationError(f"Frozen W1 seed {s} has failing gate(s): {bad}")
        if g_item.get("s1_gate_1_bound_certified") is not True:
            raise GoldCertificationError(f"Frozen W1 seed {s} missing s1_gate_1_bound_certified=True")
        rel_gap = float(g_item.get("s1_optimizer_rel_gap"))
        if not math.isfinite(rel_gap) or rel_gap > 0.01:
            raise GoldCertificationError(f"Frozen W1 seed {s} optimizer_rel_gap={rel_gap} > 0.01")
        if s2_item.get("passed") is not True:
            raise GoldCertificationError(f"Frozen W1 seed {s} failed S2")
        if s6_item.get("passed") is not True:
            raise GoldCertificationError(f"Frozen W1 seed {s} failed S6")
        s6_failures = s6_item.get("failures")
        if not isinstance(s6_failures, list) or len(s6_failures) != 0:
            raise GoldCertificationError(
                f"Frozen W1 seed {s} has invalid/non-empty S6 failures: {s6_failures!r}"
            )
        s6_signposts = s6_item.get("signposts")
        if not isinstance(s6_signposts, list) or len(s6_signposts) < 1:
            raise GoldCertificationError(f"Frozen W1 seed {s} missing S6 signposts evidence")
        for sp_idx, sp in enumerate(s6_signposts):
            if not isinstance(sp, Mapping) or sp.get("passed") is not True:
                raise GoldCertificationError(
                    f"Frozen W1 seed {s} S6 signpost[{sp_idx}] did not pass: {sp!r}"
                )
        s6_controls = s6_item.get("controls")
        if not isinstance(s6_controls, list) or len(s6_controls) < 1:
            raise GoldCertificationError(f"Frozen W1 seed {s} missing S6 controls evidence")
        for ct_idx, ct in enumerate(s6_controls):
            if not isinstance(ct, Mapping) or ct.get("passed") is not True:
                raise GoldCertificationError(
                    f"Frozen W1 seed {s} S6 control[{ct_idx}] did not pass: {ct!r}"
                )
        streams = s2_item.get("streams")
        if not isinstance(streams, list) or not streams:
            raise GoldCertificationError(f"Frozen W1 seed {s} missing S2 streams")
        non_def_d = [
            float(st["d_recipe"])
            for st in streams
            if isinstance(st, Mapping)
            and not bool(st.get("defaulted_to_sop", False))
            and isinstance(st.get("d_recipe"), (int, float))
            and not isinstance(st.get("d_recipe"), bool)
        ]
        if not non_def_d:
            raise GoldCertificationError(f"Frozen W1 seed {s} has no valid S2 d_recipe streams")
        mean_d = sum(non_def_d) / len(non_def_d)
        max_d = max(non_def_d)
        p_ov = s2_item.get("p_overall")
        mean_p = float(p_ov["mean"]) if isinstance(p_ov, Mapping) and "mean" in p_ov else float(p_ov)
        if mean_d < GOLD_MIN_S2_D_GROSS or mean_p < GOLD_MIN_S2_P:
            raise GoldCertificationError(
                f"Frozen W1 seed {s} S2 below Pillar 2 floor (mean_d={mean_d:.2f}, mean_p={mean_p:.2f})"
            )
        if max_d > GOLD_MAX_CHALLENGER_D_GROSS:
            challenger_breaches.append(s)
        verified_seeds.append(s)

    if challenger_breaches:
        raise GoldCertificationError(
            f"Frozen W1 bundle has S2 stream(s) > {GOLD_MAX_CHALLENGER_D_GROSS}: seeds={challenger_breaches}"
        )

    doc_tsha = str(gates_doc["tier_spec_sha256"]).strip()
    doc_k = int(gates_doc["k_batches"])
    out: dict[str, Any] = {
        "world_id": "bioreactor",
        "tier_id": norm_tier,
        "expected_physics_sha": FROZEN_W1_BIOREACTOR_PHYSICS_SHA256,
        "expected_tier_spec_sha": doc_tsha,
        "k_batches": doc_k,
        "verified_seeds": verified_seeds,
        "gates_path": gates_path,
        "s2_s6_path": s2_s6_path,
    }

    if target_seed is not None:
        t_seed = int(target_seed)
        if t_seed not in gates_by_seed or t_seed not in s2_by_seed:
            raise GoldCertificationError(
                f"Pre-spend Gold cert gate failed: seed={t_seed} is not in frozen W1 rev2 certified pool "
                f"{verified_seeds} for bioreactor {norm_tier}"
            )
        vstar_dir = (resolved_dir.parent / "vstar_cache").resolve()
        tier_rev = str(gates_doc.get("tier_revision") or "LDB-v2.0")
        vc_path = (
            vstar_dir
            / f"s1_bound_seed_{t_seed}_{norm_tier}_{tier_rev}_k{doc_k}_{doc_tsha[:12]}_{FROZEN_W1_BIOREACTOR_PHYSICS_SHA256[:12]}.json"
        )
        if not vc_path.is_file():
            raise GoldCertificationError(
                f"Frozen W1 vstar_cache certificate missing for seed={t_seed}: {vc_path}"
            )
        vc_bytes = vc_path.read_bytes()
        vc_sha256 = hashlib.sha256(vc_bytes).hexdigest()
        vc_doc = json.loads(vc_bytes.decode("utf-8"))
        if str(vc_doc.get("world_physics_sha256") or "").strip() != FROZEN_W1_BIOREACTOR_PHYSICS_SHA256:
            raise GoldCertificationError(f"Frozen W1 vstar_cache physics sha mismatch: {vc_path}")
        if str(vc_doc.get("tier_spec_sha256") or "").strip() != doc_tsha:
            raise GoldCertificationError(f"Frozen W1 vstar_cache tier_spec_sha256 mismatch: {vc_path}")
        if _parse_strict_cert_int(vc_doc.get("k_batches")) != doc_k:
            raise GoldCertificationError(f"Frozen W1 vstar_cache k_batches mismatch: {vc_path}")
        if vc_doc.get("gate_1_bound_certified") is not True:
            raise GoldCertificationError(f"Frozen W1 vstar_cache gate_1_bound_certified != True: {vc_path}")
        vc_gap = float(vc_doc.get("optimizer_rel_gap"))
        if not math.isfinite(vc_gap) or vc_gap > 0.01:
            raise GoldCertificationError(f"Frozen W1 vstar_cache optimizer_rel_gap={vc_gap} > 0.01")
        opt_plan = vc_doc.get("optimum_plan")
        if not isinstance(opt_plan, Mapping) or not opt_plan:
            raise GoldCertificationError(f"Frozen W1 vstar_cache missing optimum_plan: {vc_path}")
        v_opt = float(vc_doc["v_optimum"])
        g_vstar = float(gates_by_seed[t_seed]["v_star_dollars"])
        if abs(v_opt - g_vstar) > 1e-6:
            raise GoldCertificationError(
                f"Frozen W1 cross-file V* mismatch on seed={t_seed}: vstar_cache={v_opt} != gates={g_vstar}"
            )
        streams = s2_by_seed[t_seed]["streams"]
        max_d = max(
            float(st["d_recipe"])
            for st in streams
            if isinstance(st, Mapping) and not bool(st.get("defaulted_to_sop", False))
        )
        chal_obj = {
            "status": "PASS",
            "passed": True,
            "max_allowed_d_gross": GOLD_MAX_CHALLENGER_D_GROSS,
            "max_challenger_d_gross": max_d,
            "checked_count": len(streams),
            "violating_count": 0,
            "source": "frozen_w1_rev2_s2_s6_bundle",
        }
        bound_s1 = dict(vc_doc)
        bound_s1["world_id"] = "bioreactor"
        bound_s1["tier_id"] = norm_tier
        bound_s1["seed"] = t_seed
        bound_s1["s1_challenger_bound"] = chal_obj
        bound_s1["challenger_bound"] = chal_obj
        out["target"] = {
            "matched_path": vc_path,
            "matched_sha256": vc_sha256,
            "matched_rec": gates_by_seed[t_seed],
            "matched_container": gates_doc,
            "target_info": {
                "verified": True,
                "eligible": True,
                "reasons": [],
                "cert_path": str(vc_path),
                "world_id": "bioreactor",
                "tier_id": norm_tier,
                "seed": t_seed,
                "k_batches": doc_k,
                "world_physics_sha256": FROZEN_W1_BIOREACTOR_PHYSICS_SHA256,
                "tier_spec_sha256": doc_tsha,
                "optimizer_rel_gap": vc_gap,
                "all_passed": True,
                "s1_challenger_bound": chal_obj,
                "s1_cert": bound_s1,
                "frozen_w1_rev2_bundle": True,
            },
        }
    return out


def evaluate_tier_gold_cohort_readiness(
    cert_dir: Path | str | None,
    *,
    world_id: str,
    tier_id: str,
    expected_physics_sha: str,
    expected_tier_spec_sha: str | None = None,
    min_k_batches: int = 2000,
    min_val_seeds: int = 3,
    required_decision_k: int | None = None,
    parsed_payloads: Sequence[tuple[Path, str, Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate shared single-authority Gold cohort readiness for ``(world_id, tier_id)``."""
    resolved_world = str(world_id or DEFAULT_WORLD_ID).strip() or DEFAULT_WORLD_ID
    norm_tier = str(tier_id).strip().upper()
    exp_phys = str(expected_physics_sha).strip()
    exp_tier_sha = (
        str(expected_tier_spec_sha).strip()
        if expected_tier_spec_sha is not None and str(expected_tier_spec_sha).strip()
        else None
    )
    resolved_dir = (
        Path(str(cert_dir)).expanduser().resolve()
        if cert_dir is not None and str(cert_dir).strip()
        else None
    )

    if parsed_payloads is None or (resolved_dir is not None and resolved_world == "bioreactor"):
        try:
            w1_bundle = _verify_frozen_w1_bioreactor_bundle(
                resolved_dir,
                world_id=resolved_world,
                tier_id=norm_tier,
                expected_physics_sha=exp_phys,
                expected_tier_spec_sha=exp_tier_sha,
                min_k_batches=int(min_k_batches),
                min_sealed_seeds=int(min_val_seeds),
                required_decision_k=required_decision_k,
            )
        except GoldCertificationError as exc:
            w1_bundle = None
            if (
                resolved_world == "bioreactor"
                and exp_phys == FROZEN_W1_BIOREACTOR_PHYSICS_SHA256
                and resolved_dir is not None
                and (resolved_dir / f"ldb_v2_gates_{norm_tier}_rev2_sealed.json").is_file()
            ):
                return {
                    "world_id": resolved_world,
                    "tier_id": norm_tier,
                    "cert_dir": str(resolved_dir),
                    "expected_physics_sha": exp_phys,
                    "expected_tier_spec_sha": exp_tier_sha,
                    "min_k_batches": int(min_k_batches),
                    "min_val_seeds": int(min_val_seeds),
                    "required_decision_k": int(required_decision_k) if required_decision_k is not None else None,
                    "tier_ready": False,
                    "reasons": [str(exc)],
                    "qualifying_val_seeds": [],
                    "qualifying_val_seed_count": 0,
                    "missing_prefix_val_seeds": [],
                    "qualifying_k_values": [],
                    "k_batches": None,
                    "failed_val_seeds": {},
                    "failed_val_seed_ids": [],
                    "challenger_violating_seeds": [],
                    "challenger_violating_val_seeds": [],
                    "tier_spec_mismatch_seeds": [],
                    "skipped_stale_physics_files": [],
                    "saw_single_cell_files": False,
                    "frozen_w1_rev2_bundle": True,
                    "issues": [str(exc)],
                }
        if w1_bundle is not None:
            return {
                "world_id": resolved_world,
                "tier_id": norm_tier,
                "cert_dir": str(resolved_dir),
                "expected_physics_sha": exp_phys,
                "expected_tier_spec_sha": w1_bundle["expected_tier_spec_sha"],
                "min_k_batches": int(min_k_batches),
                "min_val_seeds": int(min_val_seeds),
                "required_decision_k": int(required_decision_k) if required_decision_k is not None else None,
                "tier_ready": True,
                "reasons": [],
                "qualifying_val_seeds": list(w1_bundle["verified_seeds"]),
                "qualifying_val_seed_count": len(w1_bundle["verified_seeds"]),
                "missing_prefix_val_seeds": [],
                "qualifying_k_values": [int(w1_bundle["k_batches"])],
                "k_batches": int(w1_bundle["k_batches"]),
                "failed_val_seeds": {},
                "failed_val_seed_ids": [],
                "challenger_violating_seeds": [],
                "challenger_violating_val_seeds": [],
                "tier_spec_mismatch_seeds": [],
                "skipped_stale_physics_files": [],
                "saw_single_cell_files": False,
                "frozen_w1_rev2_bundle": True,
                "issues": [],
            }

    loaded_payloads: list[tuple[Path, str, Mapping[str, Any]]]
    if parsed_payloads is not None:
        loaded_payloads = list(parsed_payloads)
    else:
        loaded_payloads = []
        cand_paths: list[Path] = []
        if resolved_dir is not None:
            if resolved_dir.is_file():
                cand_paths.append(resolved_dir)
            elif resolved_dir.is_dir():
                cand_paths.extend(sorted(p.resolve() for p in resolved_dir.glob("*.json")))
        for cand in cand_paths:
            try:
                raw_bytes = cand.read_bytes()
                file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                raw = json.loads(raw_bytes.decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                continue
            if isinstance(raw, Mapping):
                loaded_payloads.append((cand, file_sha256, raw))

    def _is_container_payload(raw: Mapping[str, Any]) -> bool:
        return isinstance(raw.get("results"), list) or isinstance(raw.get("seeds"), list)

    def _rec_physics(rec: Mapping[str, Any], cont: Mapping[str, Any]) -> str:
        s1_raw = rec.get("s1")
        s1_block: Mapping[str, Any] = s1_raw if isinstance(s1_raw, Mapping) else rec
        return str(
            s1_block.get("world_physics_sha256")
            or rec.get("world_physics_sha256")
            or cont.get("world_physics_sha256")
            or ""
        ).strip()

    def _rec_tier_sha(rec: Mapping[str, Any], cont: Mapping[str, Any]) -> str:
        s1_raw = rec.get("s1")
        s1_block: Mapping[str, Any] = s1_raw if isinstance(s1_raw, Mapping) else rec
        return str(
            s1_block.get("tier_spec_sha256")
            or rec.get("tier_spec_sha256")
            or cont.get("tier_spec_sha256")
            or ""
        ).strip()

    valid_cell_val_seeds: set[int] = set()
    failed_val_seeds: dict[int, str] = {}
    invalid_val_seeds: dict[int, str] = {}
    valid_cell_sealed_seeds: set[int] = set()
    failed_sealed_seeds: dict[int, str] = {}
    invalid_sealed_seeds: dict[int, str] = {}
    retired_sealed_seeds: set[int] = set()
    challenger_violating_seeds: set[int] = set()
    challenger_violating_val_seeds: set[int] = set()
    tier_spec_mismatch_seeds: set[int] = set()
    cell_passing_k_values: set[int] = set()
    cell_val_k_values: set[int] = set()
    saw_single_cell_file_for_tier = False

    valid_container_val_seeds: set[int] = set()
    container_failed_val_seeds: dict[int, str] = {}
    container_invalid_val_seeds: dict[int, str] = {}
    valid_container_sealed_seeds: set[int] = set()
    container_failed_sealed_seeds: dict[int, str] = {}
    container_invalid_sealed_seeds: dict[int, str] = {}
    container_retired_sealed_seeds: set[int] = set()
    container_challenger_violating_seeds: set[int] = set()
    container_challenger_violating_val_seeds: set[int] = set()
    container_tier_spec_mismatch_seeds: set[int] = set()
    container_passing_k_values: set[int] = set()
    container_val_k_values: set[int] = set()

    skipped_stale_physics_files: list[dict[str, Any]] = []
    val_seed_errors: list[str] = []

    def _classify_record(
        rec: Mapping[str, Any],
        *,
        cont: Mapping[str, Any],
        cand: Path,
        seed_val: int,
        valid_val_out: set[int],
        failed_val_out: dict[int, str],
        invalid_val_out: dict[int, str],
        valid_sealed_out: set[int],
        failed_sealed_out: dict[int, str],
        invalid_sealed_out: dict[int, str],
        retired_sealed_out: set[int],
        chal_all_out: set[int],
        chal_val_out: set[int],
        tier_mismatch_out: set[int],
        passing_k_out: set[int],
        val_k_out: set[int],
    ) -> None:
        seed_int = int(seed_val)
        seed_pool = classify_seed_pool(seed_int)
        rec_phys = _rec_physics(rec, cont)
        if rec_phys and rec_phys != exp_phys:
            skipped_stale_physics_files.append(
                {"file": cand.name, "seed": seed_int, "world_physics_sha256": rec_phys}
            )
            return

        # Challenger breaches on ANY seed pool (DEV, VAL, SEALED, custom) block the tier.
        if _record_has_explicit_challenger_violation(rec):
            chal_all_out.add(seed_int)
            if seed_pool == "validation":
                chal_val_out.add(seed_int)
            val_seed_errors.append(
                f"{cand.name}: explicit s1_challenger_bound violation on seed={seed_int} ({seed_pool})"
            )

        rec_tier_sha = _rec_tier_sha(rec, cont)
        tier_sha_disagrees = bool(
            exp_tier_sha is not None and (not rec_tier_sha or rec_tier_sha != exp_tier_sha)
        )
        if tier_sha_disagrees and rec.get("all_passed") is True:
            tier_mismatch_out.add(seed_int)
            val_seed_errors.append(
                f"{cand.name}: all_passed=True cell seed={seed_int} has mismatched "
                f"tier_spec_sha256={rec_tier_sha!r} != {exp_tier_sha!r}"
            )

        if seed_int in RETIRED_PUBLIC_TRACE_SEEDS:
            retired_sealed_out.add(seed_int)

        # Validate Gold criteria with required_decision_k=None first so mixed K values across
        # passing cells (e.g. K=2000 and K=3000) are always surfaced rather than silently dropped.
        cls_base = classify_gold_cell_outcome(
            rec,
            expected_world_id=resolved_world,
            expected_tier_id=norm_tier,
            expected_seed=seed_int,
            expected_physics_sha=exp_phys,
            expected_tier_spec_sha=exp_tier_sha,
            min_k_batches=int(min_k_batches),
            required_decision_k=None,
            container=cont,
            source_path=cand,
        )
        if cls_base["outcome"] != GOLD_CELL_OUTCOME_PASS:
            msg = str(cls_base["reason"] or "Gold cell failed")
            # Re-verify required_decision_k if specified before allowing scientific_failure to satisfy prefix.
            is_valid_sci_fail = cls_base["outcome"] == GOLD_CELL_OUTCOME_SCIENTIFIC_FAILURE
            if is_valid_sci_fail and required_decision_k is not None:
                prov_k = int(cls_base["provenance"]["resolved_k_batches"])
                if prov_k != int(required_decision_k):
                    is_valid_sci_fail = False
            if seed_pool == "validation":
                if is_valid_sci_fail:
                    failed_val_out.setdefault(seed_int, msg)
                else:
                    invalid_val_out.setdefault(seed_int, msg)
            elif seed_int in ACTIVE_SEALED_LEADERBOARD_SEEDS:
                if is_valid_sci_fail:
                    failed_sealed_out.setdefault(seed_int, msg)
                else:
                    invalid_sealed_out.setdefault(seed_int, msg)
            val_seed_errors.append(msg)
            return

        res_base = cls_base["validated"]

        obs_k = int(res_base["k_batches"])
        passing_k_out.add(obs_k)
        if seed_pool == "validation":
            val_k_out.add(obs_k)
            if required_decision_k is not None and obs_k != int(required_decision_k):
                msg = (
                    f"Pre-spend Gold cert gate failed ({cand}): decision_eval_k={int(required_decision_k)} "
                    f"!= cert k_batches={obs_k}"
                )
                invalid_val_out.setdefault(seed_int, msg)
                val_seed_errors.append(msg)
                return
            valid_val_out.add(seed_int)
        elif seed_int in ACTIVE_SEALED_LEADERBOARD_SEEDS:
            if required_decision_k is not None and obs_k != int(required_decision_k):
                msg = (
                    f"Pre-spend Gold cert gate failed ({cand}): decision_eval_k={int(required_decision_k)} "
                    f"!= cert k_batches={obs_k}"
                )
                invalid_sealed_out.setdefault(seed_int, msg)
                val_seed_errors.append(msg)
                return
            valid_sealed_out.add(seed_int)

    for cand, _cand_sha256, raw in loaded_payloads:
        if _is_container_payload(raw):
            cont_world = str(raw.get("world_id") or raw.get("suite") or "").strip()
            cont_phys = str(raw.get("world_physics_sha256") or "").strip()
            if cont_world == resolved_world and cont_phys and cont_phys != exp_phys:
                val_seed_errors.append(f"{cand.name}: stale container world_physics_sha256")
                continue
            for item_seed, item_rec in iter_container_cert_records(
                raw,
                world_id=resolved_world,
                tier_id=norm_tier,
            ):
                _classify_record(
                    item_rec,
                    cont=raw,
                    cand=cand,
                    seed_val=int(item_seed),
                    valid_val_out=valid_container_val_seeds,
                    failed_val_out=container_failed_val_seeds,
                    invalid_val_out=container_invalid_val_seeds,
                    valid_sealed_out=valid_container_sealed_seeds,
                    failed_sealed_out=container_failed_sealed_seeds,
                    invalid_sealed_out=container_invalid_sealed_seeds,
                    retired_sealed_out=container_retired_sealed_seeds,
                    chal_all_out=container_challenger_violating_seeds,
                    chal_val_out=container_challenger_violating_val_seeds,
                    tier_mismatch_out=container_tier_spec_mismatch_seeds,
                    passing_k_out=container_passing_k_values,
                    val_k_out=container_val_k_values,
                )
            continue

        rec_world = str(raw.get("world_id") or "").strip()
        rec_tier = str(raw.get("tier_id") or "").strip().upper()
        rec_seed = _parse_strict_cert_int(raw.get("seed"))
        if rec_seed is None or rec_tier != norm_tier:
            continue
        if rec_world != resolved_world and not (not rec_world and resolved_world == DEFAULT_WORLD_ID):
            continue
        saw_single_cell_file_for_tier = True
        _classify_record(
            raw,
            cont=raw,
            cand=cand,
            seed_val=int(rec_seed),
            valid_val_out=valid_cell_val_seeds,
            failed_val_out=failed_val_seeds,
            invalid_val_out=invalid_val_seeds,
            valid_sealed_out=valid_cell_sealed_seeds,
            failed_sealed_out=failed_sealed_seeds,
            invalid_sealed_out=invalid_sealed_seeds,
            retired_sealed_out=retired_sealed_seeds,
            chal_all_out=challenger_violating_seeds,
            chal_val_out=challenger_violating_val_seeds,
            tier_mismatch_out=tier_spec_mismatch_seeds,
            passing_k_out=cell_passing_k_values,
            val_k_out=cell_val_k_values,
        )

    # Anti-spoofing: if individual cell files exist for this (world, tier), count ONLY validated cell files
    # (container/summary JSON alone cannot backfill missing or failing individual cell certificates).
    if saw_single_cell_file_for_tier:
        effective_failed = failed_val_seeds
        effective_invalid_val = invalid_val_seeds
        effective_failed_sealed = failed_sealed_seeds
        effective_invalid_sealed = invalid_sealed_seeds
        effective_retired_sealed = sorted(retired_sealed_seeds)
        effective_chal_all = sorted(challenger_violating_seeds)
        effective_chal_val = sorted(challenger_violating_val_seeds)
        effective_tier_mismatch = sorted(tier_spec_mismatch_seeds)
        qualifying_k_values = sorted(cell_passing_k_values | cell_val_k_values)
        qualifying_val_seeds = sorted(
            valid_cell_val_seeds
            - set(effective_failed.keys())
            - set(effective_invalid_val.keys())
            - challenger_violating_val_seeds
            - tier_spec_mismatch_seeds
        )
        qualifying_sealed_seeds = sorted(
            valid_cell_sealed_seeds
            - set(effective_failed_sealed.keys())
            - set(effective_invalid_sealed.keys())
            - challenger_violating_seeds
            - tier_spec_mismatch_seeds
        )
    else:
        effective_failed = container_failed_val_seeds
        effective_invalid_val = container_invalid_val_seeds
        effective_failed_sealed = container_failed_sealed_seeds
        effective_invalid_sealed = container_invalid_sealed_seeds
        effective_retired_sealed = sorted(container_retired_sealed_seeds)
        effective_chal_all = sorted(container_challenger_violating_seeds)
        effective_chal_val = sorted(container_challenger_violating_val_seeds)
        effective_tier_mismatch = sorted(container_tier_spec_mismatch_seeds)
        qualifying_k_values = sorted(container_passing_k_values | container_val_k_values)
        qualifying_val_seeds = sorted(
            valid_container_val_seeds
            - set(effective_failed.keys())
            - set(effective_invalid_val.keys())
            - container_challenger_violating_val_seeds
            - container_tier_spec_mismatch_seeds
        )
        qualifying_sealed_seeds = sorted(
            valid_container_sealed_seeds
            - set(effective_failed_sealed.keys())
            - set(effective_invalid_sealed.keys())
            - container_challenger_violating_seeds
            - container_tier_spec_mismatch_seeds
        )

    reasons: list[str] = []
    if len(qualifying_k_values) > 1:
        reasons.append("mixed_k_batches_in_tier_cohort")
        val_seed_errors.append(
            f"mixed_k_batches_in_tier_cohort: observed qualifying K values {qualifying_k_values}"
        )
    if (
        required_decision_k is not None
        and qualifying_k_values
        and set(qualifying_k_values) != {int(required_decision_k)}
    ):
        reasons.append(f"required_decision_k_mismatch:{int(required_decision_k)}")
    if effective_chal_all:
        reasons.append(f"challenger_violating_seeds:{effective_chal_all}")
    if effective_tier_mismatch:
        reasons.append(f"tier_spec_sha256_mismatch_seeds:{effective_tier_mismatch}")
    if len(qualifying_val_seeds) < int(min_val_seeds):
        reasons.append(
            f"insufficient_qualifying_val_seeds:{len(qualifying_val_seeds)}/{int(min_val_seeds)}"
        )

    # ONLY valid full-protocol measurements (passing or scientifically failed) count as screened.
    # Invalid/legacy/fast/incomplete/mismatched measurements NEVER satisfy the ascending prefix.
    missing_prefix_val_seeds: list[int] = []
    if qualifying_val_seeds:
        cutoff_seed = max(qualifying_val_seeds)
        screened_val_seeds = set(qualifying_val_seeds) | set(effective_failed.keys())
        missing_prefix_val_seeds = [
            s for s in range(min(VAL_SEEDS), cutoff_seed) if s not in screened_val_seeds
        ]
        if missing_prefix_val_seeds:
            reasons.append(f"missing_ascending_screening_prefix:{missing_prefix_val_seeds}")
            val_seed_errors.append(
                f"missing_ascending_screening_prefix: unscreened VAL seeds before cutoff {cutoff_seed}: "
                f"{missing_prefix_val_seeds}"
            )

    missing_prefix_sealed_seeds: list[int] = []
    if qualifying_sealed_seeds:
        cutoff_sealed = max(qualifying_sealed_seeds)
        screened_sealed_seeds = set(qualifying_sealed_seeds) | set(effective_failed_sealed.keys())
        missing_prefix_sealed_seeds = [
            s for s in range(min(ACTIVE_SEALED_LEADERBOARD_SEEDS), cutoff_sealed) if s not in screened_sealed_seeds
        ]
        if missing_prefix_sealed_seeds:
            reasons.append(f"missing_ascending_sealed_screening_prefix:{missing_prefix_sealed_seeds}")
            val_seed_errors.append(
                f"missing_ascending_sealed_screening_prefix: unscreened sealed seeds before cutoff {cutoff_sealed}: "
                f"{missing_prefix_sealed_seeds}"
            )

    k_homogeneous = len(qualifying_k_values) <= 1 and (
        required_decision_k is None
        or not qualifying_k_values
        or set(qualifying_k_values) == {int(required_decision_k)}
    )
    tier_ready = (
        len(qualifying_val_seeds) >= int(min_val_seeds)
        and len(effective_chal_all) == 0
        and len(effective_tier_mismatch) == 0
        and len(missing_prefix_val_seeds) == 0
        and len(missing_prefix_sealed_seeds) == 0
        and k_homogeneous
    )
    return {
        "world_id": resolved_world,
        "tier_id": norm_tier,
        "cert_dir": str(resolved_dir) if resolved_dir is not None else None,
        "expected_physics_sha": exp_phys,
        "expected_tier_spec_sha": exp_tier_sha,
        "min_k_batches": int(min_k_batches),
        "min_val_seeds": int(min_val_seeds),
        "required_decision_k": int(required_decision_k) if required_decision_k is not None else None,
        "tier_ready": bool(tier_ready),
        "reasons": reasons,
        "qualifying_val_seeds": qualifying_val_seeds,
        "qualifying_val_seed_count": len(qualifying_val_seeds),
        "missing_prefix_val_seeds": missing_prefix_val_seeds,
        "qualifying_sealed_seeds": qualifying_sealed_seeds,
        "qualifying_sealed_seed_count": len(qualifying_sealed_seeds),
        "failed_sealed_seeds": dict(sorted(effective_failed_sealed.items())),
        "failed_sealed_seed_ids": sorted(effective_failed_sealed.keys()),
        "invalid_sealed_seeds": dict(sorted(effective_invalid_sealed.items())),
        "invalid_sealed_seed_ids": sorted(effective_invalid_sealed.keys()),
        "retired_sealed_seeds": effective_retired_sealed,
        "missing_prefix_sealed_seeds": missing_prefix_sealed_seeds,
        "qualifying_k_values": qualifying_k_values,
        "k_batches": qualifying_k_values[0] if len(qualifying_k_values) == 1 else None,
        "failed_val_seeds": dict(sorted(effective_failed.items())),
        "failed_val_seed_ids": sorted(effective_failed.keys()),
        "invalid_val_seeds": dict(sorted(effective_invalid_val.items())),
        "invalid_val_seed_ids": sorted(effective_invalid_val.keys()),
        "challenger_violating_seeds": effective_chal_all,
        "challenger_violating_val_seeds": effective_chal_val,
        "tier_spec_mismatch_seeds": effective_tier_mismatch,
        "skipped_stale_physics_files": skipped_stale_physics_files,
        "saw_single_cell_files": saw_single_cell_file_for_tier,
        "issues": val_seed_errors,
    }


def locate_gold_cert_for_cell(
    *,
    world_id: str,
    world_physics_sha256: str,
    tier_id: str,
    seed: int,
    tier_spec_sha256: str | None = None,
    cert_dir: Path | str | None = None,
    s1_cert_json: Path | str | None = None,
    min_k_batches: int = 2000,
    required_decision_k: int | None = None,
    allow_historical_replay: bool = False,
) -> tuple[Path, str, Mapping[str, Any], Mapping[str, Any], dict[str, Any], list[tuple[Path, str, Mapping[str, Any]]]]:
    """Locate and fail-closed validate a Gold cell certificate in ``cert_dir`` or ``s1_cert_json``."""
    resolved_world = str(world_id or DEFAULT_WORLD_ID).strip() or DEFAULT_WORLD_ID
    norm_tier = str(tier_id).strip().upper()
    resolved_dir = Path(str(cert_dir)).expanduser().resolve() if cert_dir is not None and str(cert_dir).strip() else None
    if cert_dir is not None and (resolved_dir is None or not resolved_dir.exists()):
        raise GoldCertificationError(
            f"Pre-spend Gold cert gate failed: --cert-dir does not exist: {resolved_dir}"
        )

    if int(seed) in RETIRED_PUBLIC_TRACE_SEEDS and not bool(allow_historical_replay):
        raise GoldCertificationError(
            f"Pre-spend Gold cert gate failed: seed={int(seed)} is retired from active sealed pools "
            "(pass allow_historical_replay=True for an ineligible historical replay)"
        )

    if s1_cert_json is None:
        w1_bundle = _verify_frozen_w1_bioreactor_bundle(
            resolved_dir,
            world_id=resolved_world,
            tier_id=norm_tier,
            expected_physics_sha=world_physics_sha256,
            expected_tier_spec_sha=tier_spec_sha256,
            min_k_batches=int(min_k_batches),
            required_decision_k=required_decision_k,
            target_seed=int(seed),
        )
        if w1_bundle is not None and "target" in w1_bundle:
            tgt = w1_bundle["target"]
            return (
                tgt["matched_path"],
                tgt["matched_sha256"],
                tgt["matched_rec"],
                tgt["matched_container"],
                tgt["target_info"],
                [],
            )

    candidates: list[Path] = []
    if resolved_dir is not None:
        if resolved_dir.is_file():
            candidates.append(resolved_dir)
        elif resolved_dir.is_dir():
            world_slug = _world_cert_slug(resolved_world)
            preferred_names = [
                f"{world_slug}_{norm_tier}_seed{int(seed)}.json",
                f"{world_slug}_{tier_id}_seed{int(seed)}.json",
                f"v3_cert_{norm_tier}.json",
                f"ldb_v2_gates_{norm_tier}_rev2_sealed.json",
                f"ldb_v2_gates_{norm_tier}_sealed.json",
                f"ldb_v2_gates_{norm_tier}.json",
                f"ldb_gates_{norm_tier}.json",
                f"{world_slug}_summary.json",
                "summary.json",
            ]
            seen_cand: set[Path] = set()
            for fname in preferred_names:
                p = (resolved_dir / fname).resolve()
                if p.is_file() and p not in seen_cand:
                    seen_cand.add(p)
                    candidates.append(p)
            for p in sorted(resolved_dir.glob("*.json")):
                rp = p.resolve()
                if rp not in seen_cand:
                    seen_cand.add(rp)
                    candidates.append(rp)
    if s1_cert_json is not None and str(s1_cert_json).strip():
        sp = Path(str(s1_cert_json)).expanduser().resolve()
        if sp.is_file() and sp not in candidates:
            candidates.append(sp)

    if not candidates:
        raise GoldCertificationError(
            f"Pre-spend Gold cert gate failed: no Gold certificate found for "
            f"(world={resolved_world!r}, tier={norm_tier!r}, seed={int(seed)})"
            + (f" in {resolved_dir}" if resolved_dir is not None else "")
        )

    parsed_payloads: list[tuple[Path, str, Mapping[str, Any]]] = []
    for cand in candidates:
        try:
            raw_bytes = cand.read_bytes()
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            continue
        if isinstance(raw, Mapping):
            parsed_payloads.append((cand, file_sha256, raw))

    def _is_container_payload(raw: Mapping[str, Any]) -> bool:
        return isinstance(raw.get("results"), list) or isinstance(raw.get("seeds"), list)

    single_cell_match: tuple[Path, str, Mapping[str, Any], Mapping[str, Any]] | None = None
    container_match: tuple[Path, str, Mapping[str, Any], Mapping[str, Any]] | None = None
    for cand, file_sha256, raw in parsed_payloads:
        hit = match_cert_record_in_payload(
            raw,
            world_id=resolved_world,
            tier_id=norm_tier,
            seed=int(seed),
        )
        if hit is None:
            continue
        rec, cont = hit
        if not _is_container_payload(raw):
            single_cell_match = (cand, file_sha256, rec, cont)
            break
        if container_match is None:
            container_match = (cand, file_sha256, rec, cont)

    selected_match = single_cell_match if single_cell_match is not None else container_match
    if selected_match is None:
        raise GoldCertificationError(
            f"Pre-spend Gold cert gate failed: no matching cell certificate for "
            f"(world={resolved_world!r}, tier={norm_tier!r}, seed={int(seed)})"
            + (f" in {resolved_dir}" if resolved_dir is not None else "")
        )

    matched_path, matched_sha256, matched_rec, matched_container = selected_match
    target_info = validate_gold_cell_certificate(
        matched_rec,
        expected_world_id=resolved_world,
        expected_tier_id=norm_tier,
        expected_seed=int(seed),
        expected_physics_sha=world_physics_sha256,
        expected_tier_spec_sha=tier_spec_sha256,
        min_k_batches=int(min_k_batches),
        required_decision_k=required_decision_k,
        container=matched_container,
        source_path=matched_path,
    )
    return matched_path, matched_sha256, matched_rec, matched_container, target_info, parsed_payloads


class _ReplayWorkstation:
    """Deterministic workstation shim backed by recorded outputs and durations."""

    def __init__(self, initial_files: Mapping[str, str] | None = None) -> None:
        self._files: dict[str, str] = dict(initial_files or {})
        self._notepad_dir = Path("/tmp/replay_notepad")
        self._next_exec: WorkstationExecResult | None = None
        self._next_bg_job: Mapping[str, Any] | None = None
        self._last_sleep_charged_seconds: float = 0.0
        self._frozen = True

    @property
    def backend_kind(self) -> str:
        return "replay"

    @property
    def notepad_dir(self) -> Path:
        return self._notepad_dir

    @property
    def last_sleep_charged_seconds(self) -> float:
        return self._last_sleep_charged_seconds

    def queue_recorded_exec(
        self,
        recorded: Mapping[str, Any] | None,
        *,
        sleep_charged_seconds: float = 0.0,
    ) -> None:
        if recorded is None:
            self._next_exec = None
            self._next_bg_job = None
            return
        if "exit_code" in recorded or "raw_wall_seconds" in recorded:
            sleep_val = float(recorded.get("sleep_charged_seconds", sleep_charged_seconds) or 0.0)
            self._next_exec = WorkstationExecResult(
                exit_code=int(recorded.get("exit_code", 0)),
                stdout=str(recorded.get("stdout", "")),
                stderr=str(recorded.get("stderr", "")),
                raw_wall_seconds=float(recorded.get("raw_wall_seconds", 0.0)),
                charged_minutes=int(recorded.get("charged_minutes", 0)),
                timed_out_idle=bool(recorded.get("timed_out_idle", False)),
                spilled_output_path=(
                    str(recorded["spilled_output_path"])
                    if recorded.get("spilled_output_path") is not None
                    else None
                ),
                sleep_charged_seconds=sleep_val,
            )
        if "job_id" in recorded or "core_hours_charged" in recorded:
            self._next_bg_job = dict(recorded)

    def apply_fs_writes(self, fs_writes: Mapping[str, str]) -> None:
        for path, content in fs_writes.items():
            self._files[str(path)] = str(content)

    def start(self, *, sim_now_iso: str, boot_iso: str, lab_order_filename: str, lab_order_text: str) -> None:
        self._files[lab_order_filename] = lab_order_text

    def step_clock(
        self,
        sim_now_iso: str,
        uptime_seconds: float,
        *,
        shift_remaining_seconds: float | None = None,
    ) -> None:
        return None

    def freeze(self) -> None:
        self._frozen = True

    def thaw(self) -> None:
        self._frozen = False

    def exec(self, command: str, *, idle_timeout_seconds: float = 60.0) -> WorkstationExecResult:
        if self._next_exec is None:
            raise ReplayMismatchError(f"missing recorded workstation exec result for {command!r}")
        res = self._next_exec
        self._next_exec = None
        self._last_sleep_charged_seconds = float(res.sleep_charged_seconds)
        return res

    def submit_background_job(
        self,
        *,
        job_id: str,
        command: str,
        snapshot_files: Sequence[str],
        sim_now_iso: str,
    ) -> Mapping[str, Any]:
        if self._next_bg_job is None:
            raise ReplayMismatchError(f"missing recorded background job result for {command!r}")
        rec = dict(self._next_bg_job)
        self._next_bg_job = None
        return rec

    def read_file(self, path: str) -> str:
        if path not in self._files:
            raise FileNotFoundError(path)
        return self._files[path]

    def write_file(self, path: str, content: str, *, sim_ns: int | None = None) -> None:
        self._files[path] = content

    def edit_file(self, path: str, target: str, replacement: str, *, sim_ns: int | None = None) -> None:
        if path not in self._files:
            raise FileNotFoundError(path)
        if target not in self._files[path]:
            raise ValueError(f"target not found in {path}")
        self._files[path] = self._files[path].replace(target, replacement, 1)

    def delete_file(self, path: str) -> None:
        if path not in self._files:
            raise FileNotFoundError(path)
        del self._files[path]

    def list_files(self, root: str = ".") -> tuple[str, ...]:
        return tuple(sorted(self._files))

    def restamp_mtimes(self, sim_ns: int) -> None:
        return None

    def snapshot(self, dest_dir: Path) -> Mapping[str, Any]:
        return {"files": dict(self._files)}

    def restore(self, snapshot_dir: Path, metadata: Mapping[str, Any]) -> None:
        self._files = dict(metadata.get("files", {}))

    def stop(self) -> None:
        return None


def replay_action_log(
    action_log: Sequence[ActionLogEntry | Mapping[str, Any]],
    *,
    world_plugin: WorldPlugin,
    metadata: RunMetadata,
    ledger_factory: Callable[[WorldPlugin, Any, SimulatedClock], Any] | None = None,
    lab_service_factory: Callable[[WorldPlugin, Any, int, SimulatedClock, EventQueue, HookRegistry, Any], Any] | None = None,
    predictor_validator: Any | None = None,
    lab_order_filename: str = "work_order.md",
    strict: bool = True,
) -> ReplayReport:
    """Deterministically replay a recorded action log per SPEC-v2 §4(a).

    Replays with recorded foreground compute durations and workstation outputs,
    re-executing lab operations, simulated clock, event queue, hook registry,
    ledger, and harness formatting live, then verifying byte-identical equality
    across lab responses, simulated clock, ledger, and harness text.
    """
    from .runtime import WorkcellRuntime  # lazy to avoid module-import cycle

    entries = [
        entry if isinstance(entry, ActionLogEntry) else ActionLogEntry.from_dict(entry)
        for entry in action_log
    ]
    world = world_plugin.generate_world(metadata.run_seed, metadata.tier_id)
    tier_spec = dict(world_plugin.tier_spec(metadata.tier_id))
    start_iso = str(tier_spec["start_iso"])
    deadline_days = int(tier_spec["deadline_days"])
    hours_allocated = float(tier_spec["hours_allocated"])

    from datetime import datetime, timedelta

    start_dt = datetime.fromisoformat(start_iso)
    deadline_iso = (
        str(tier_spec["deadline_iso"])
        if "deadline_iso" in tier_spec
        else (start_dt + timedelta(days=deadline_days)).isoformat()
    )
    clock = SimulatedClock(
        start_iso=start_iso,
        deadline_iso=deadline_iso,
        timezone=world_plugin.site_timezone,
        hours_allocated=hours_allocated,
        **resolve_clock_timing(tier_spec),
    )
    event_queue = EventQueue(run_seed=metadata.run_seed)
    hook_registry = HookRegistry()

    if ledger_factory is not None:
        ledger = ledger_factory(world_plugin, tier_spec, clock)
    else:
        from .ledger import ProjectLedger  # type: ignore[import-not-found]

        ledger = ProjectLedger.from_tier_spec(tier_spec)

    if lab_service_factory is not None:
        lab_service = lab_service_factory(
            world_plugin, world, metadata.run_seed, clock, event_queue, hook_registry, ledger
        )
    else:
        from .lab_service import LabService  # type: ignore[import-not-found]

        lab_service = LabService(
            world_plugin=world_plugin,
            world=world,
            run_seed=metadata.run_seed,
            tier_id=metadata.tier_id,
            clock=clock,
            event_queue=event_queue,
            hook_registry=hook_registry,
            ledger=ledger,
        )

    meta_order_filename: str | None = None
    if isinstance(metadata.model_profile, Mapping):
        raw_meta_fname = metadata.model_profile.get("lab_order_filename")
        if isinstance(raw_meta_fname, str) and raw_meta_fname.strip():
            meta_order_filename = raw_meta_fname.strip()
    if meta_order_filename is None:
        raw_attr = getattr(metadata, "lab_order_filename", None)
        if isinstance(raw_attr, str) and raw_attr.strip():
            meta_order_filename = raw_attr.strip()
    resolved_order_filename = (
        meta_order_filename
        if (
            lab_order_filename is None
            or (lab_order_filename == "work_order.md" and meta_order_filename == "SYSTEM_PROMPT.md")
        )
        else lab_order_filename
    ) or "work_order.md"

    order_text = world_plugin.lab_order_text(world, metadata.tier_id)
    replay_ws = _ReplayWorkstation({resolved_order_filename: order_text})
    ledger_snap = _snapshot_component(ledger)
    raw_allowance = ledger_snap.get("request_allowance")
    replay_request_allowance = int(raw_allowance) if raw_allowance is not None else None
    with tempfile.TemporaryDirectory(prefix="workcell_replay_") as tmp_dir:
        runtime = WorkcellRuntime(
            world_plugin=world_plugin,
            world=world,
            metadata=metadata,
            clock=clock,
            event_queue=event_queue,
            hook_registry=hook_registry,
            ledger=ledger,
            lab_service=lab_service,
            workstation=replay_ws,
            client=None,
            model="replay",
            harness_dir=Path(tmp_dir),
            lab_order_filename=resolved_order_filename,
            request_allowance=replay_request_allowance,
            predictor_validator=predictor_validator,
        )

        mismatches: list[str] = []
        lab_responses: list[Mapping[str, Any]] = []
        harness_texts: list[str] = []
        steps_verified = 0

        for entry in entries:
            if entry.kind == "turn_start":
                used_tools = bool(entry.used_tools)
                runtime.begin_replay_turn(used_tools=used_tools)
                if entry.fs_writes:
                    replay_ws.apply_fs_writes(entry.fs_writes)
                steps_verified += 1
            elif entry.kind in {"tool_call", "final_window_tool"}:
                assert entry.tool_name is not None
                replay_ws.queue_recorded_exec(
                    entry.recorded_exec,
                    sleep_charged_seconds=entry.sleep_charged_seconds,
                )
                is_final = entry.kind == "final_window_tool"
                # If a predictor validation occurred in live run, supply recorded validation
                # when no custom validator is supplied.
                if (
                    entry.tool_name in {"validate_predictor", "submit_predictor"}
                    and entry.recorded_exec is not None
                ):
                    runtime.queue_replay_predictor_result(entry.recorded_exec)
                reply_dict, harness_text = runtime.execute_tool_for_replay(
                    entry.tool_name,
                    entry.arguments,
                    final_window=is_final,
                    malformed_error=entry.malformed_error,
                )
                if entry.fs_writes:
                    replay_ws.apply_fs_writes(entry.fs_writes)
                harness_texts.append(harness_text)
                if entry.tool_name in {"place_order", "poll_order", "list_orders"}:
                    lab_responses.append(reply_dict)
                    if entry.expected_lab_response is not None:
                        actual_json = canonical_json(reply_dict)
                        expected_json = canonical_json(entry.expected_lab_response)
                        if actual_json != expected_json:
                            mismatches.append(
                                f"seq={entry.seq} lab response mismatch for {entry.tool_name}: "
                                f"{actual_json} != {expected_json}"
                            )
                if entry.expected_harness_text is not None and harness_text != entry.expected_harness_text:
                    mismatches.append(
                        f"seq={entry.seq} harness text mismatch for {entry.tool_name}"
                    )
                steps_verified += 1
            elif entry.kind == "final_window_rejected":
                err_msg = (
                    entry.malformed_error
                    or f"Tool {entry.tool_name!r} is not available after the work order closes."
                )
                harness_text = runtime._format_tool_content({"ok": False, "error": err_msg})
                harness_texts.append(harness_text)
                if entry.expected_harness_text is not None and harness_text != entry.expected_harness_text:
                    mismatches.append(
                        f"seq={entry.seq} final_window_rejected harness text mismatch for {entry.tool_name}"
                    )
                steps_verified += 1
            elif entry.kind == "empty_turn":
                harness_text = runtime.execute_empty_turn_for_replay()
                harness_texts.append(harness_text)
                if entry.expected_harness_text is not None and harness_text != entry.expected_harness_text:
                    mismatches.append(f"seq={entry.seq} empty_turn harness text mismatch")
                steps_verified += 1
            else:
                steps_verified += 1

            if entry.expected_sim_time_iso is not None and clock.now_iso != entry.expected_sim_time_iso:
                mismatches.append(
                    f"seq={entry.seq} sim_time mismatch: {clock.now_iso} != {entry.expected_sim_time_iso}"
                )
            if entry.expected_ledger is not None:
                actual_ledger = canonical_json(_snapshot_component(ledger))
                expected_ledger = canonical_json(entry.expected_ledger)
                if actual_ledger != expected_ledger:
                    mismatches.append(
                        f"seq={entry.seq} ledger mismatch: {actual_ledger} != {expected_ledger}"
                    )

        report = ReplayReport(
            ok=not mismatches,
            steps_verified=steps_verified,
            mismatches=tuple(mismatches),
            final_clock_state=clock.snapshot_state(),
            final_ledger_state=_snapshot_component(ledger),
            lab_responses=tuple(lab_responses),
            harness_texts=tuple(harness_texts),
        )
        if strict and not report.ok:
            raise ReplayMismatchError("; ".join(report.mismatches))
        return report
