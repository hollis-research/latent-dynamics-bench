"""Shared immutable types, enums, and configuration records for the engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from enum import StrEnum
from typing import Any, Mapping, Sequence


QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)
MAX_ACTIVE_HOOKS = 16
MAX_QUEUED_ORDERS = 64
INLINE_OUTPUT_MAX_CHARS = 12_000
INLINE_OUTPUT_HEAD_CHARS = 4_000
INLINE_OUTPUT_TAIL_CHARS = 4_000
HANDOFF_MAX_TOKENS = 12_000
COMPACTION_TRIGGER_TOKENS = 128_000


def to_cents(amount: int | float | str | Decimal) -> int:
    """Convert a dollar amount to exact integer cents using half-up rounding."""
    if isinstance(amount, bool):
        raise TypeError("boolean cannot be converted to cents")
    dec = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(dec * 100)


def cents_to_dollars_str(cents: int) -> str:
    """Format exact integer cents as a dollar string with two decimals."""
    sign = "-" if cents < 0 else ""
    abs_cents = abs(cents)
    return f"{sign}${abs_cents // 100:,}.{abs_cents % 100:02d}"


@dataclass(frozen=True)
class MoneyCents:
    """Exact USD amount stored in integer cents."""

    cents: int

    @classmethod
    def from_dollars(cls, amount: int | float | str | Decimal) -> "MoneyCents":
        return cls(cents=to_cents(amount))

    @property
    def dollars(self) -> float:
        return self.cents / 100.0

    def __add__(self, other: "MoneyCents") -> "MoneyCents":
        return MoneyCents(self.cents + other.cents)

    def __sub__(self, other: "MoneyCents") -> "MoneyCents":
        return MoneyCents(self.cents - other.cents)

    def __str__(self) -> str:
        return cents_to_dollars_str(self.cents)


@dataclass(frozen=True)
class DurationMinutes:
    """Simulated duration expressed in whole minutes."""

    minutes: int

    def __post_init__(self) -> None:
        if self.minutes < 0:
            raise ValueError("duration minutes must be non-negative")


@dataclass(frozen=True)
class CoreHours:
    """Background compute allocation/usage in core-hours."""

    core_hours: float

    def __post_init__(self) -> None:
        if self.core_hours < 0:
            raise ValueError("core_hours must be non-negative")


class OrderStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StopReason(StrEnum):
    DECLARED_FINISH = "declared_finish"
    HOURS_EXHAUSTED = "hours_exhausted"
    DEADLINE_REACHED = "deadline_reached"
    REQUEST_ALLOWANCE = "request_allowance"
    INFRASTRUCTURE_INCIDENT = "infrastructure_incident"


@dataclass(frozen=True)
class OrderRequest:
    """Agent-submitted laboratory order."""

    order_type: str
    payload: Mapping[str, Any]
    idempotency_key: str | None = None


@dataclass(frozen=True)
class OrderRecord:
    """Trusted server-side record of a submitted laboratory order."""

    order_id: str
    order_type: str
    payload: Mapping[str, Any]
    canonical_hash: str
    replicate_index: int
    placed_at_iso: str
    placed_day: str
    ready_at_iso: str
    cost_cents: int
    status: OrderStatus
    failure_reason: str | None = None


@dataclass(frozen=True)
class OrderResult:
    """Result released strictly at or after ``ready_at_iso``."""

    order_id: str
    status: OrderStatus
    ready_at_iso: str
    data: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class WakeHook:
    """Registered event wake-up hook."""

    hook_id: str
    event_type: str
    target_id: str
    created_at_iso: str


@dataclass(frozen=True)
class WorkstationExecResult:
    """Outcome of a foreground workstation command."""

    exit_code: int
    stdout: str
    stderr: str
    raw_wall_seconds: float
    charged_minutes: int
    timed_out_idle: bool = False
    spilled_output_path: str | None = None
    sleep_charged_seconds: float = 0.0
    cpu_seconds: float | None = None


@dataclass(frozen=True)
class BackgroundJobRecord:
    """Trusted record for a scheduled workstation background job."""

    job_id: str
    command: str
    snapshot_files: tuple[str, ...]
    started_at_iso: str
    ready_at_iso: str
    cpu_seconds: float
    core_hours_charged: float
    status: str
    output_paths: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class LedgerSnapshot:
    """Agent-visible snapshot of project money, hours, compute, and request allowance."""

    sim_time_iso: str
    budget_total_cents: int
    budget_spent_cents: int
    budget_remaining_cents: int
    hours_allocated: float
    hours_used: float
    hours_remaining: float
    compute_core_hours_allocated: float
    compute_core_hours_used: float
    compute_core_hours_remaining: float
    requests_used: int
    request_allowance: int
    line_items: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ProductionPlan:
    """Validated production recipe submitted for Decision score D."""

    payload: Mapping[str, Any]


@dataclass(frozen=True)
class ConditionSpec:
    """One sealed or envelope condition passed to ``predict(condition)``."""

    case_id: str
    stratum: str  # "textbook" or "surprise"
    parameters: Mapping[str, Any]


@dataclass(frozen=True)
class PredictionQuantiles:
    """Five quantiles per prediction target."""

    targets: Mapping[str, tuple[float, float, float, float, float]]


@dataclass(frozen=True)
class BatchOutcome:
    """Single simulated production-scale batch outcome."""

    seed: int
    batch_value_dollars: float
    rejected: bool
    metrics: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CampaignScore:
    """Decision score D and secondary diagnostics."""

    d_score: float
    gross_d_descriptor: float
    v_plan: float
    v_standard: float
    v_optimum: float
    eval_se: float
    batch_rejection_prob: float
    worst_decile_mean: float
    lab_spent_dollars: float
    n_batches: int
    defaulted_to_sop: bool = False
    p_luck: float | None = None
    intervention_count: int | None = None
    d_recipe_score: float = 0.0
    d_recipe_eval_se: float = 0.0
    v_plan_gross: float = 0.0
    d_net_score: float = 0.0
    lab_spend_drag_d: float = 0.0
    rd_roi_multiple: float | None = None
    campaign_all_pass_prob: float = 1.0
    d_recipe_unclipped: float = 0.0
    d_net_unclipped: float = 0.0
    budget_normalized_net_gain: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict preserving all legacy and balanced fields."""
        return {
            "d_score": self.d_score,
            "gross_d_descriptor": self.gross_d_descriptor,
            "v_plan": self.v_plan,
            "v_standard": self.v_standard,
            "v_optimum": self.v_optimum,
            "eval_se": self.eval_se,
            "batch_rejection_prob": self.batch_rejection_prob,
            "worst_decile_mean": self.worst_decile_mean,
            "lab_spent_dollars": self.lab_spent_dollars,
            "n_batches": self.n_batches,
            "defaulted_to_sop": self.defaulted_to_sop,
            "p_luck": self.p_luck,
            "intervention_count": self.intervention_count,
            "d_recipe_score": self.d_recipe_score,
            "d_recipe_eval_se": self.d_recipe_eval_se,
            "v_plan_gross": self.v_plan_gross,
            "d_net_score": self.d_net_score,
            "lab_spend_drag_d": self.lab_spend_drag_d,
            "rd_roi_multiple": self.rd_roi_multiple,
            "campaign_all_pass_prob": self.campaign_all_pass_prob,
            "d_recipe_unclipped": self.d_recipe_unclipped,
            "d_net_unclipped": self.d_net_unclipped,
            "budget_normalized_net_gain": self.budget_normalized_net_gain,
        }


@dataclass(frozen=True)
class PredictionScore:
    """Prediction score P and stratum/target breakdowns."""

    p_score: float
    textbook_p: float
    surprise_p: float
    per_target_p: Mapping[str, float]
    case_bootstrap_ci: tuple[float, float]
    crash_count: int
    total_cases: int
    missing_script: bool = False


@dataclass(frozen=True)
class ConcurrencyConfig:
    """Host concurrency and core-pinning profile recorded per run."""

    max_concurrent_runs: int = 4
    threads_per_run: int = 4
    housekeeping_threads: int = 4
    performance_governor: bool = False
    turbo_disabled: bool = False


@dataclass(frozen=True)
class RunMetadata:
    """Provenance record stored with every run."""

    git_commit: str
    spec_sha256: str
    lab_order_sha256: str
    tier_spec_sha256: str
    model_profile: Mapping[str, Any]
    concurrency: ConcurrencyConfig
    world_id: str
    tier_id: str
    run_seed: int
    is_development_world: bool = True
    tier_revision: str = "LDB-v2.0"
    world_physics_sha256: str = ""
    envelope_spec_sha256: str = ""
    seed_pool: str = "dev"
    world_difficulty_stratum: str = "unknown"
