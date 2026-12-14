"""Reusable domain-agnostic world authoring kit for ``workcell.worlds.*``.

Provides validated continuous parameter spaces, strict markdown templating,
canonical ``LDB-v2.0`` tier/envelope constructors, zero-diagnostics policies,
target specs, and ``BaseWorldPlugin`` so World #2+ require zero core engine
duplication.

Boundary rule: imports ONLY Python stdlib and ``workcell.{world_api, types, canonical}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence

from workcell.types import BatchOutcome, ConditionSpec, OrderRequest, ProductionPlan
from workcell.world_api import (
    TIER_REVISION,
    TargetSpec,
    WorldPlugin,
    compute_world_physics_sha256,
)


_UNRESOLVED_PLACEHOLDER_RE = re.compile(r"\{\{[^{}]*\}\}")


def _validate_bound_pair(name: str, pair: Sequence[float]) -> tuple[float, float]:
    if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
        raise ValueError(f"bounds[{name!r}] must be a (low, high) 2-tuple")
    raw_lo, raw_hi = pair[0], pair[1]
    if isinstance(raw_lo, bool) or isinstance(raw_hi, bool):
        raise TypeError(f"bounds[{name!r}] entries must be numeric, not bool")
    if not isinstance(raw_lo, (int, float)) or not isinstance(raw_hi, (int, float)):
        raise TypeError(f"bounds[{name!r}] entries must be numeric")
    lo, hi = float(raw_lo), float(raw_hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"bounds[{name!r}] entries must be finite")
    if lo > hi:
        raise ValueError(f"bounds[{name!r}] lower bound {lo} exceeds upper bound {hi}")
    return (lo, hi)


def validate_bounded_payload(
    payload: Any,
    bounds: Mapping[str, tuple[float, float]],
    *,
    allow_extra: bool = False,
) -> tuple[bool, str | None]:
    """Validate that ``payload`` is a mapping of finite numeric fields inside ``bounds``."""
    if not isinstance(payload, Mapping):
        return False, "Payload must be a JSON object."

    normalized_bounds = {str(k): _validate_bound_pair(str(k), v) for k, v in bounds.items()}
    expected_keys = set(normalized_bounds.keys())
    provided_keys = {str(k) for k in payload.keys()}

    missing = sorted(expected_keys - provided_keys)
    if missing:
        return False, f"Payload missing required keys: {', '.join(missing)}."

    if not allow_extra:
        unknown = sorted(provided_keys - expected_keys)
        if unknown:
            return False, f"Payload contains unknown keys: {', '.join(unknown)}."

    for key in sorted(expected_keys):
        raw = payload[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return (
                False,
                f"Field {key!r} must be a finite number (got {type(raw).__name__}).",
            )
        fval = float(raw)
        if not math.isfinite(fval):
            return False, f"Field {key!r} must be finite (got {raw!r})."
        lo, hi = normalized_bounds[key]
        if fval < lo or fval > hi:
            return False, f"Field {key!r}={fval} is out of legal range [{lo}, {hi}]."

    return True, None


@dataclass(frozen=True)
class ContinuousParamSpace:
    """Validated bounded continuous parameter space with optional central stratum."""

    bounds: Mapping[str, tuple[float, float]]
    central_bounds: Mapping[str, tuple[float, float]] | None = None
    units: Mapping[str, str] = field(default_factory=dict)
    descriptions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bounds:
            raise ValueError("ContinuousParamSpace.bounds must be non-empty")
        clean_bounds: dict[str, tuple[float, float]] = {
            str(k): _validate_bound_pair(str(k), v) for k, v in self.bounds.items()
        }
        object.__setattr__(self, "bounds", clean_bounds)

        if self.central_bounds is not None:
            clean_central: dict[str, tuple[float, float]] = {}
            for k, (lo, hi) in clean_bounds.items():
                if k in self.central_bounds:
                    c_lo, c_hi = _validate_bound_pair(f"central_bounds.{k}", self.central_bounds[k])
                    eff_lo = max(lo, c_lo)
                    eff_hi = min(hi, c_hi)
                    if eff_lo > eff_hi:
                        raise ValueError(
                            f"central_bounds[{k!r}] does not overlap legal bounds [{lo}, {hi}]"
                        )
                    clean_central[k] = (eff_lo, eff_hi)
                else:
                    clean_central[k] = (lo, hi)
            extra_central = set(str(k) for k in self.central_bounds) - set(clean_bounds)
            if extra_central:
                raise ValueError(
                    f"central_bounds contains unknown parameter(s): {', '.join(sorted(extra_central))}"
                )
            object.__setattr__(self, "central_bounds", clean_central)

        object.__setattr__(self, "units", {str(k): str(v) for k, v in self.units.items()})
        object.__setattr__(self, "descriptions", {str(k): str(v) for k, v in self.descriptions.items()})

    def keys(self) -> tuple[str, ...]:
        """Return parameter names in definition order."""
        return tuple(self.bounds.keys())

    def bounds_dict(self) -> dict[str, list[float]]:
        """Return JSON-ready ``{name: [lo, hi]}`` mapping sorted by parameter name."""
        return {k: [float(lo), float(hi)] for k, (lo, hi) in sorted(self.bounds.items())}

    def central_bounds_dict(self) -> dict[str, list[float]]:
        """Return JSON-ready central stratum ``{name: [lo, hi]}`` mapping sorted by name."""
        src = self.central_bounds if self.central_bounds is not None else self.bounds
        return {k: [float(lo), float(hi)] for k, (lo, hi) in sorted(src.items())}

    def validate(self, payload: Any, *, allow_extra: bool = False) -> tuple[bool, str | None]:
        """Validate ``payload`` against this parameter space."""
        return validate_bounded_payload(payload, self.bounds, allow_extra=allow_extra)

    def clip(self, payload: Mapping[str, Any]) -> dict[str, float]:
        """Clip numeric values for all parameters in this space into legal ``bounds``."""
        out: dict[str, float] = {}
        for k, (lo, hi) in self.bounds.items():
            if k not in payload:
                raise KeyError(f"missing parameter {k!r}")
            raw = payload[k]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ValueError(f"parameter {k!r} must be finite numeric")
            out[k] = min(hi, max(lo, float(raw)))
        return out

    def sample_uniform(
        self,
        rng: random.Random,
        *,
        central: bool = False,
        decimals: int | None = 4,
    ) -> dict[str, float]:
        """Sample a uniform point from ``bounds`` (or ``central_bounds`` when ``central=True``)."""
        active = self.central_bounds if (central and self.central_bounds is not None) else self.bounds
        out: dict[str, float] = {}
        for k, (lo, hi) in self.bounds.items():
            a_lo, a_hi = active[k]
            val = rng.uniform(a_lo, a_hi)
            if decimals is not None:
                val = min(hi, max(lo, round(val, int(decimals))))
            out[k] = float(val)
        return out

    def to_unit_cube(self, payload: Mapping[str, Any]) -> tuple[float, ...]:
        """Map a parameter dict onto ``[0, 1]^d`` in ``self.keys()`` order."""
        coords: list[float] = []
        for k, (lo, hi) in self.bounds.items():
            val = float(payload[k])
            span = hi - lo
            coords.append(0.5 if span <= 0.0 else (val - lo) / span)
        return tuple(coords)

    def from_unit_cube(self, coords: Sequence[float]) -> dict[str, float]:
        """Map a point in ``[0, 1]^d`` back to physical parameter coordinates."""
        keys = self.keys()
        if len(coords) != len(keys):
            raise ValueError(f"expected {len(keys)} coordinates, got {len(coords)}")
        out: dict[str, float] = {}
        for k, u in zip(keys, coords, strict=True):
            lo, hi = self.bounds[k]
            uf = min(1.0, max(0.0, float(u)))
            out[k] = float(lo + uf * (hi - lo))
        return out


def render_markdown_template(
    template_text: str,
    replacements: Mapping[str, Any],
) -> str:
    """Substitute ``{{key}}`` placeholders and fail strictly if any ``{{...}}`` remains."""
    text = str(template_text)
    for raw_key, raw_val in replacements.items():
        key = str(raw_key)
        token = key if (key.startswith("{{") and key.endswith("}}")) else f"{{{{{key}}}}}"
        text = text.replace(token, str(raw_val))

    unresolved = sorted(set(_UNRESOLVED_PLACEHOLDER_RE.findall(text)))
    if unresolved or "{{" in text or "}}" in text:
        detail = ", ".join(unresolved) if unresolved else "stray '{{' or '}}'"
        raise ValueError(f"Unresolved template placeholder(s) remain: {detail}")
    return text


def default_tier_spec(
    tier_id: str,
    *,
    budget_dollars: float,
    hours_allocated: float,
    deadline_days: int,
    deadline_iso: str,
    start_iso: str,
    n_batches: int,
    request_allowance: int = 200,
    batch_operating_cost: float = 0.0,
    has_standard_sop: bool = True,
    action_minutes: int = 5,
    empty_turn_minutes: int = 10,
    foreground_max_minutes: int = 5,
    batch_job_max_minutes: int = 30,
    compute_core_hours: float = 2.0,
    order_setup_minutes_experiment: int = 3,
    order_setup_minutes_assay: int = 1,
    predict_cpu_seconds_per_call: float = 2.0,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical ``LDB-v2.0`` tier specification dictionary."""
    normalized_tier = str(tier_id).strip().upper()
    if not normalized_tier:
        raise ValueError("tier_id must be non-empty")
    if float(budget_dollars) <= 0.0 or not math.isfinite(float(budget_dollars)):
        raise ValueError("budget_dollars must be finite and positive")
    if float(hours_allocated) <= 0.0 or not math.isfinite(float(hours_allocated)):
        raise ValueError("hours_allocated must be finite and positive")
    if int(deadline_days) < 1:
        raise ValueError("deadline_days must be >= 1")
    if int(n_batches) < 1:
        raise ValueError("n_batches must be >= 1")
    if int(request_allowance) < 1:
        raise ValueError("request_allowance must be >= 1")

    spec: dict[str, Any] = {
        "tier_id": normalized_tier,
        "tier_revision": TIER_REVISION,
        "budget_dollars": float(budget_dollars),
        "hours_allocated": float(hours_allocated),
        "deadline_days": int(deadline_days),
        "deadline_iso": str(deadline_iso),
        "start_iso": str(start_iso),
        "n_batches": int(n_batches),
        "request_allowance": int(request_allowance),
        "batch_operating_cost": float(batch_operating_cost),
        "has_standard_sop": bool(has_standard_sop),
        "action_minutes": int(action_minutes),
        "empty_turn_minutes": int(empty_turn_minutes),
        "foreground_max_minutes": int(foreground_max_minutes),
        "batch_job_max_minutes": int(batch_job_max_minutes),
        "compute_core_hours": float(compute_core_hours),
        "order_setup_minutes_experiment": int(order_setup_minutes_experiment),
        "order_setup_minutes_cultivation": int(order_setup_minutes_experiment),
        "order_setup_minutes_assay": int(order_setup_minutes_assay),
        "predict_cpu_seconds_per_call": float(predict_cpu_seconds_per_call),
    }
    if extra:
        for k, v in extra.items():
            key = str(k)
            if key == "tier_revision" and str(v) != TIER_REVISION:
                raise ValueError(
                    f"tier_revision must be {TIER_REVISION!r}, got {v!r}"
                )
            spec[key] = v
    spec["tier_revision"] = TIER_REVISION
    return spec


def default_envelope_spec(
    tier_id: str,
    *,
    space: ContinuousParamSpace | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    central_bounds: Mapping[str, tuple[float, float]] | None = None,
    targets: Sequence[str] = (),
    categorical: Mapping[str, Any] | None = None,
    fixed: Mapping[str, Any] | None = None,
    scales: Sequence[str] | Mapping[str, float] | None = None,
    scale_volumes_l: Mapping[str, float] | None = None,
    textbook_weight: float = 0.60,
    outer_weight: float = 0.40,
    outer_stratum_name: str = "outer",
    distribution: str = "uniform_independent",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical ``LDB-v2.0`` prediction envelope spec compatible with ``workcell.scoring.prediction``."""
    normalized_tier = str(tier_id).strip().upper()
    if not normalized_tier:
        raise ValueError("tier_id must be non-empty")

    if space is not None:
        resolved_bounds = space.bounds_dict()
        resolved_central = (
            space.central_bounds_dict()
            if (space.central_bounds is not None and scales is not None)
            else None
        )
    elif bounds is not None:
        resolved_bounds = {
            str(k): [float(lo), float(hi)]
            for k, (lo, hi) in sorted(
                ((str(k), _validate_bound_pair(str(k), v)) for k, v in bounds.items()),
                key=lambda item: item[0],
            )
        }
        resolved_central = (
            {
                str(k): [float(lo), float(hi)]
                for k, (lo, hi) in sorted(
                    ((str(k), _validate_bound_pair(str(k), v)) for k, v in central_bounds.items()),
                    key=lambda item: item[0],
                )
            }
            if central_bounds is not None
            else None
        )
    else:
        raise ValueError("default_envelope_spec requires either 'space' or 'bounds'")

    if resolved_central is not None and (not scales or not scale_volumes_l):
        raise ValueError(
            "hierarchical envelope_spec with 'central_bounds' requires non-empty 'scales' and 'scale_volumes_l'"
        )

    tb_w = float(textbook_weight)
    out_w = float(outer_weight)
    if tb_w < 0.0 or out_w < 0.0 or (tb_w + out_w) <= 0.0:
        raise ValueError("textbook_weight and outer_weight must be non-negative with positive sum")

    spec: dict[str, Any] = {
        "tier_id": normalized_tier,
        "tier_revision": TIER_REVISION,
        "distribution": str(distribution),
        "textbook_weight": tb_w,
        "outer_weight": out_w,
        "surprise_weight": out_w,
        "outer_stratum_name": str(outer_stratum_name),
        "bounds": resolved_bounds,
        "targets": [str(t) for t in targets],
    }
    if resolved_central is not None:
        spec["central_bounds"] = resolved_central
    if categorical:
        spec["categorical"] = dict(categorical)
    if fixed:
        spec["fixed"] = dict(fixed)
    if scales is not None:
        spec["scales"] = dict(scales) if isinstance(scales, Mapping) else [str(s) for s in scales]
    if scale_volumes_l is not None:
        spec["scale_volumes_l"] = {str(k): float(v) for k, v in scale_volumes_l.items()}
    if extra:
        for k, v in extra.items():
            key = str(k)
            if key == "tier_revision" and str(v) != TIER_REVISION:
                raise ValueError(
                    f"tier_revision must be {TIER_REVISION!r}, got {v!r}"
                )
            spec[key] = v
    spec["tier_revision"] = TIER_REVISION
    return spec


@dataclass(frozen=True)
class ZeroDiagnosticsPolicy:
    """Policy governing which orders are allowed or forbidden in zero-diagnostics baselines."""

    primary_action_types: frozenset[str] = frozenset()
    outcome_assay_types: frozenset[str] = frozenset()
    forbidden_order_types: frozenset[str] = frozenset()
    forbidden_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "primary_action_types",
            frozenset(str(x) for x in self.primary_action_types),
        )
        object.__setattr__(
            self,
            "outcome_assay_types",
            frozenset(str(x) for x in self.outcome_assay_types),
        )
        object.__setattr__(
            self,
            "forbidden_order_types",
            frozenset(str(x) for x in self.forbidden_order_types),
        )
        object.__setattr__(
            self,
            "forbidden_tokens",
            tuple(str(x) for x in self.forbidden_tokens),
        )

    def allowed_order_types(self) -> frozenset[str]:
        """Return all order types permitted under zero-diagnostics constraints."""
        return (self.primary_action_types | self.outcome_assay_types) - self.forbidden_order_types

    def is_order_allowed(self, order_type: str) -> bool:
        """Return True iff ``order_type`` is allowed under this zero-diagnostics policy."""
        ot = str(order_type)
        if ot in self.forbidden_order_types:
            return False
        lowered = ot.lower()
        if any(tok.lower() in lowered for tok in self.forbidden_tokens):
            return False
        allowed = self.allowed_order_types()
        return (ot in allowed) if allowed else True


class BaseWorldPlugin(WorldPlugin):
    """Reusable base class providing canonical ``LDB-v2.0`` defaults for ``WorldPlugin``."""

    SUPPORTED_TIERS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")

    def supported_tiers(self) -> tuple[str, ...]:
        """Return the ordered tuple of supported tier identifiers for this world."""
        return tuple(self.SUPPORTED_TIERS)

    def normalize_tier_id(
        self,
        tier_id: str,
        *,
        aliases: Mapping[str, str] | None = None,
    ) -> str:
        """Normalize and validate ``tier_id`` against ``self.supported_tiers()``."""
        if not isinstance(tier_id, str):
            raise ValueError(
                f"Unsupported tier {tier_id!r}; expected one of {self.supported_tiers()!r}."
            )
        normalized = tier_id.strip().upper()
        if aliases and normalized in aliases:
            normalized = str(aliases[normalized]).strip().upper()
        supported = self.supported_tiers()
        if normalized not in supported:
            raise ValueError(
                f"Unsupported tier {tier_id!r}; expected one of {supported!r}."
            )
        return normalized

    def public_holidays(self, year: int) -> frozenset[str]:
        """Default to no public holidays unless overridden by the world."""
        if isinstance(year, bool) or not isinstance(year, int) or year < 1 or year > 9999:
            raise ValueError(f"year must be an integer in 1..9999, got {year!r}")
        return frozenset()

    def visible_text_dir(self) -> Path:
        """Default to the ``visible/`` directory next to the concrete plugin module."""
        return Path(inspect.getfile(type(self))).resolve().parent / "visible"

    def target_specs(self, tier_id: str | None = None) -> tuple[TargetSpec, ...]:
        """Return ``TargetSpec`` records for ``self.prediction_targets``."""
        return tuple(TargetSpec(name=str(t)) for t in self.prediction_targets)

    def operating_notes_params(self, tier_id: str | None = None) -> Mapping[str, Any]:
        """Return world identity and timing metadata for runtime operating notes."""
        params: dict[str, Any] = {
            "company_name": self.company_name,
            "sdk_package_name": self.sdk_package_name,
            "site_timezone": self.site_timezone,
        }
        if tier_id is not None:
            spec = self.tier_spec(tier_id)
            for key in (
                "shift_minutes",
                "shift_hours",
                "shift_start_hour",
                "action_minutes",
                "empty_turn_minutes",
                "empty_minutes",
                "foreground_max_minutes",
                "batch_job_max_minutes",
                "bg_job_max_minutes",
                "compute_core_hours",
                "order_setup_minutes_experiment",
                "order_setup_minutes_cultivation",
                "order_setup_minutes_assay",
                "action_type_label",
                "deliverable_label",
                "lab_automation_note",
                "automated_equipment_label",
                "shift_schedule_clause",
            ):
                if key in spec:
                    params[key] = spec[key]
        return params

    def workstation_spec(self) -> Mapping[str, Any]:
        """Return workstation configuration metadata for this world."""
        return {
            "world_id": self.world_id,
            "company_name": self.company_name,
            "sdk_package_name": self.sdk_package_name,
            "site_timezone": self.site_timezone,
            "timezone": self.site_timezone,
        }

    def decision_dossier_metrics(self, outcome: BatchOutcome) -> Mapping[str, float]:
        """Extract numeric decision metrics from a simulated ``BatchOutcome``."""
        return {str(k): float(v) for k, v in outcome.metrics.items()}

    def plant_bulletins(
        self,
        world: Any,
        tier_id: str,
        sim_now_iso: str,
    ) -> Sequence[Mapping[str, Any]]:
        """Default to no active plant bulletins unless overridden by the world."""
        return ()

    def equipment_manual_text(self, tier_id: str) -> str | None:
        """Default to ``None`` (runtime copies raw ``visible/equipment_manual.md``)."""
        return None

    def sdk_reference_text(self, tier_id: str) -> str | None:
        """Default to ``None`` (runtime copies raw ``visible/sdk_reference.md``)."""
        return None

    def sample_envelope_conditions(
        self,
        world: Any,
        tier_id: str,
        *,
        n_draws: int,
        seed: int,
    ) -> list[dict[str, Any]] | None:
        """Optional world-specific envelope condition drawer with full world schema keys.

        Returning ``None`` falls back to ``workcell.scoring.prediction.sample_envelope_conditions``.
        """
        return None

    def zero_diagnostics_policy(self, tier_id: str | None = None) -> ZeroDiagnosticsPolicy:
        """Infer a ``ZeroDiagnosticsPolicy`` from ``equipment_catalogue(tier_id)`` when provided."""
        if tier_id is None:
            return ZeroDiagnosticsPolicy()
        cat = self.equipment_catalogue(tier_id)
        primary: set[str] = set()
        outcome: set[str] = set()
        forbidden: set[str] = set()
        for raw_otype, raw_entry in cat.items():
            otype = str(raw_otype)
            entry = raw_entry if isinstance(raw_entry, Mapping) else {}
            cls = self.order_class(otype, tier_id)
            if cls is None and isinstance(entry, Mapping):
                raw_cls = entry.get("order_class") or entry.get("role")
                cls = str(raw_cls).strip().lower() if isinstance(raw_cls, str) and raw_cls.strip() else None
            allowed_flag = entry.get("zero_diagnostics_allowed")
            if allowed_flag is False or cls in {"diagnostic", "calibration", "qc", "standard"}:
                forbidden.add(otype)
            elif cls in {"experiment", "cultivation", "trial", "primary"}:
                primary.add(otype)
            elif cls in {"outcome_assay", "outcome"}:
                outcome.add(otype)
        return ZeroDiagnosticsPolicy(
            primary_action_types=frozenset(primary),
            outcome_assay_types=frozenset(outcome),
            forbidden_order_types=frozenset(forbidden),
        )

    def physics_sha256(self) -> str:
        """Compute deterministic SHA-256 over this world's package sources and core scoring."""
        pkg_dir = Path(inspect.getfile(type(self))).resolve().parent
        return compute_world_physics_sha256(pkg_dir)


__all__ = [
    "BaseWorldPlugin",
    "BatchOutcome",
    "ConditionSpec",
    "ContinuousParamSpace",
    "OrderRequest",
    "ProductionPlan",
    "TIER_REVISION",
    "TargetSpec",
    "ZeroDiagnosticsPolicy",
    "default_envelope_spec",
    "default_tier_spec",
    "render_markdown_template",
    "validate_bounded_payload",
]
