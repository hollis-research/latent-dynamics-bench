"""Trusted-side API/inference spend tracking and operator pause review (O-010).

Strictly separated from ``workcell.ledger`` (in-world project money/hours/compute).
Never reachable from ``workcell.worlds`` or workstation runtime code.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from organon.labos.phase_spend import PhaseSpend, PhaseSpendError
from organon.labos.spend_review import (
    O010_DRAW_THRESHOLD_USD,
    O010_PROGRAM_ID,
    O010_PROGRAM_THRESHOLD_USD,
    SpendReview,
    default_o010_spend_config,
)


@dataclass(frozen=True)
class SpendGuardConfig:
    """Trusted spend guard configuration for O-010 hosted runs."""

    program_id: str = O010_PROGRAM_ID
    program_threshold_usd: str = O010_PROGRAM_THRESHOLD_USD
    draw_threshold_usd: str = O010_DRAW_THRESHOLD_USD
    policy_path: Path | None = None
    ledger_path: Path | None = None
    artifact_dir: Path | None = None


def resolve_policy_ledger_path(policy_path: Path | str) -> Path:
    """Validate a phase spend policy JSON file and return its resolved SQLite ledger path."""
    resolved_policy = Path(policy_path).expanduser().resolve()
    if not resolved_policy.is_file():
        raise PhaseSpendError(f"phase spend policy file not found: {resolved_policy}")
    try:
        raw_policy = json.loads(resolved_policy.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PhaseSpendError(f"invalid phase spend policy JSON: {resolved_policy}") from exc
    if (
        not isinstance(raw_policy, Mapping)
        or not isinstance(raw_policy.get("ledger"), str)
        or not raw_policy["ledger"].strip()
    ):
        raise PhaseSpendError("phase spend policy must be a JSON object with a non-empty 'ledger' path")
    if "limit_usd" not in raw_policy or not isinstance(raw_policy.get("routes"), Mapping) or not raw_policy["routes"]:
        raise PhaseSpendError("phase spend policy must define 'limit_usd' and a non-empty 'routes' mapping")
    return (resolved_policy.parent / raw_policy["ledger"]).resolve()


def create_phase_spend_and_review(
    *,
    run_id: str,
    policy_path: Path | str,
    artifact_dir: Path | str | None = None,
    base_dir: Path | str | None = None,
    snapshot_fn: Callable[[], Mapping[str, Any]] | None = None,
    program_id: str | None = None,
    program_threshold_usd: str | int | float | Decimal | None = None,
    draw_threshold_usd: str | int | float | Decimal | None = None,
    poll_seconds: float = 1.0,
    forbidden_ledger_paths: Sequence[Path | str] = (),
) -> tuple[PhaseSpend, SpendReview]:
    """Initialize isolated ``PhaseSpend`` and pause-only ``SpendReview`` for O-010.

    ``PhaseSpend`` requires a JSON phase spend policy file (defining ``ledger``,
    ``limit_usd``, and pinned ``routes``). The resulting ``SpendReview`` is bound
    to the exact same ``PhaseSpend`` instance (``phase.spend_review is review``)
    and stores operator review artifacts under ``artifact_dir`` (defaulting to
    ``default_o010_spend_config(base_dir or phase.path.parent)["artifact_dir"]``).
    ``SpendReview`` is strictly pause-only (``phase.operation_deadline`` remains ``None``).
    """
    resolved_policy = Path(policy_path).expanduser().resolve()
    ledger_path = resolve_policy_ledger_path(resolved_policy)
    forbidden = {Path(p).expanduser().resolve() for p in forbidden_ledger_paths}
    if ledger_path in forbidden:
        raise PhaseSpendError(f"refusing to share isolated O-010 ledger with forbidden path: {ledger_path}")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    phase = PhaseSpend(str(resolved_policy))
    phase.operation_deadline = None

    cfg_base = base_dir if base_dir is not None else phase.path.parent
    cfg = default_o010_spend_config(cfg_base)
    resolved_artifact_dir = (
        Path(artifact_dir).expanduser().resolve()
        if artifact_dir is not None
        else Path(cfg["artifact_dir"]).expanduser().resolve()
    )
    resolved_artifact_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    resolved_program_id = cfg["program_id"] if program_id is None else program_id
    resolved_program_threshold = (
        program_threshold_usd
        if program_threshold_usd is not None
        else (cfg["program_threshold_usd"] if resolved_program_id == O010_PROGRAM_ID else None)
    )
    resolved_draw_threshold = (
        draw_threshold_usd
        if draw_threshold_usd is not None
        else (cfg["draw_threshold_usd"] if resolved_program_id == O010_PROGRAM_ID else None)
    )

    review = SpendReview(
        phase,
        draw_id=run_id,
        program_id=resolved_program_id,
        program_threshold_usd=resolved_program_threshold,
        draw_threshold_usd=resolved_draw_threshold,
        artifact_dir=resolved_artifact_dir,
        snapshot=snapshot_fn,
        poll_seconds=poll_seconds,
    )
    phase.spend_review = review
    if review.phase is not phase or phase.spend_review is not review:
        raise PhaseSpendError("SpendReview failed to bind exclusively to PhaseSpend")
    return phase, review


__all__ = [
    "O010_DRAW_THRESHOLD_USD",
    "O010_PROGRAM_ID",
    "O010_PROGRAM_THRESHOLD_USD",
    "PhaseSpend",
    "PhaseSpendError",
    "SpendGuardConfig",
    "SpendReview",
    "create_phase_spend_and_review",
    "default_o010_spend_config",
    "resolve_policy_ledger_path",
]
