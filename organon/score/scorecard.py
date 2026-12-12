"""Stable, comparable scorecard schema for model and scripted campaigns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class CheckpointScore:
    budget_fraction: float
    credits_spent: float
    rfs: float
    normalized_mse: float | None
    label: str = "budget"
    predictor_source: str | None = None
    submission_status: str | None = None
    baseline_rfs: float | None = None
    baseline_normalized_mse: float | None = None
    rfs_delta_from_baseline: float | None = None
    normalized_mse_delta_from_baseline: float | None = None
    baseline_relative_score: float | None = None
    # What structure the submission standing at this checkpoint named, scored
    # against the hidden generator.  Carried per checkpoint so a campaign that
    # recognizes the lattice early and never converts it into a working model
    # is visible as a trajectory rather than only as a terminal pair.
    structural_attainment: float | None = None
    structure_profile: str | None = None
    commitment: dict[str, Any] | None = None
    skill_raw: float | None = None
    skill_display: float | None = None
    divergence_count: int | None = None


@dataclass
class Scorecard:
    campaign_id: str
    entrant_kind: Literal["model", "scripted_baseline"]
    universe_seed: int
    model: str | None
    config_digest: str
    initial_credits: float
    status: Literal["running", "completed", "aborted"] = "running"
    schema_version: str = "organon.scorecard.v7"
    # Which difficulty band this universe falls in.  Two campaigns on two seeds
    # are comparable within a stratum and are openly not comparable across one,
    # so the stratum travels with the score rather than being recoverable only
    # by re-deriving it later.
    difficulty_stratum: str | None = None
    # Calibration over the pre-registered prediction chain.  Reported beside the
    # score and never folded into it: how well a campaign modelled the universe
    # and whether it knew what it believed before it looked are different
    # questions, and combining them would make both unreadable.
    predictions: dict[str, Any] = field(default_factory=dict)
    # Which parts of the hidden generator the campaign named, measured against
    # ground truth on the trusted side.  Reported beside the score and never
    # folded into it: recognizing structure and building a theory that predicts
    # are different capabilities, and a benchmark that reports only the second
    # cannot separate a campaign that found nothing from one that recovered the
    # whole observable lattice and then failed at system identification.  Both
    # land at RFS zero; only this field tells them apart.
    structure: dict[str, Any] = field(default_factory=dict)
    # Whether any byte the entrant could read carried the generator's own
    # state.  Swept at the end of every campaign against the actual sandbox
    # contents rather than against a list of things the harness meant to write,
    # because the v13 leak was written by harness code that was behaving as
    # designed.  `breached: true` voids this campaign's structural and accuracy
    # numbers: an entrant that could read the answer was not measured.
    containment: dict[str, Any] = field(default_factory=dict)
    # The scale this campaign's accuracy number should be read against, in
    # normalized-MSE units, computed trusted-side on this seed's own probe
    # suite.  The harness default is literal zero on every channel, and the
    # sensors carry a large constant offset, so most of the apparent distance
    # between the default and any submission is that offset rather than any
    # understanding: on seed 1701 the default sits at 31.185 and the best
    # constant at 1.788, and every entrant ever measured has landed between
    # 2.0 and 4.1.  Reporting improvement against the default measured the
    # calibration.  `best_constant_bound` is the floor a submission has to
    # clear before its distance from the default means anything.
    accuracy_reference: dict[str, Any] = field(default_factory=dict)
    checkpoints: list[CheckpointScore] = field(default_factory=list)
    layer_attainment_events: list[dict[str, Any]] = field(default_factory=list)
    credits: dict[str, Any] = field(
        default_factory=lambda: {
            "spent": 0.0,
            "remaining": 0.0,
            "by_category": {},
            "by_agent": {},
        }
    )
    wipe: dict[str, Any] = field(
        default_factory=lambda: {
            "scheduled_fraction": 0.5,
            "occurred": False,
            "pre_score": None,
            "post_score": None,
            "recovery_delta": None,
        }
    )
    artifacts: dict[str, str] = field(default_factory=dict)
    ledger_verified: bool = False
    telemetry: dict[str, Any] = field(default_factory=dict)
    abort_reason: str | None = None
    started_at: str = field(default_factory=utc_now)
    completed_at: str | None = None
    condition: str | None = None
    condition_digest: str | None = None
    substrate_version: str | None = None

    def finish(self, status: Literal["completed", "aborted"], reason: str | None = None) -> None:
        self.status = status
        self.abort_reason = reason
        self.completed_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: Path | str) -> Path:
        destination = Path(path).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
        return destination


def comparable_scorecard_keys() -> set[str]:
    """Top-level fields shared by model and scripted baseline scorecards."""

    return set(Scorecard("x", "model", 0, "m", "d", 1).to_dict())
