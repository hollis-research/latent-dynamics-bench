"""Trusted out-of-process laboratory service with strict temporal gating and HTTP RPC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from datetime import date, datetime, time, timedelta
import hashlib
import heapq
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
from pathlib import Path
import re
import socketserver
import threading
from types import MappingProxyType
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from zoneinfo import ZoneInfo

from organon.containment import (
    BREACH_KINDS,
    MAX_SCANNED_BYTES,
    GeneratorFingerprint,
    _value_key,
    generator_fingerprint,
    scan_payload,
    sweep_agent_visible,
)
from organon.leak_audit import audit_agent_visible

from .canonical import canonical_sha256, canonicalize_value, derive_lab_noise_seed
from .clock import BusinessCalendar, ClockError, SimulatedClock, resolve_clock_timing
from .events import EventError, EventQueue, HookRegistry
from .ledger import ProjectLedger
from .types import (
    MAX_QUEUED_ORDERS,
    QUANTILE_LEVELS,
    OrderRecord,
    OrderRequest,
    OrderResult,
    OrderStatus,
    ProductionPlan,
    cents_to_dollars_str,
    to_cents,
)
from .world_api import WorldPlugin


_BANNED_NAME_RE = re.compile(
    r"(?i)(?<![a-z0-9_])(?:shiftwork|organon|workcell|labos|hidden\s+dynamics|blank\s+bench|a-lab)(?![a-z0-9_])"
)

# Tool-output spill files produced by `_truncate_and_spill(..., prefix="read"|"exec")`
# mirror agent-originated workspace reads or shell stdout/stderr. They remain in
# `harness_authored` for strict value/key/canary/internal-term containment checks,
# but are not harness-authored prose for `_AGENT_AUTHORED_EXEMPT_LEAK_TERMS`
# (any original harness-authored file read by the agent is still scanned directly).
_AGENT_CONTENT_SPILL_RE = re.compile(r"(?:^|/)(?:exports|\.tool_output)/(?:read|exec)_\d{4}\.txt$")

# Generic scientific/engineering terms that are forbidden in *harness-authored*
# agent-visible text (via organon.leak_audit.FORBIDDEN_AGENT_TERMS) but are
# ordinary vocabulary when written by an agent in its own workspace scripts,
# notebooks, or reasoning traces (e.g., "# Fit against ground truth DCW", "rk4").
_AGENT_AUTHORED_EXEMPT_LEAK_TERMS: frozenset[str] = frozenset({
    "ground truth",
    "rk4",
    "eigenvalue",
    "eigenvector",
    "oscillator",
    "coupling matrix",
    "damping coefficient",
    "natural frequency",
    "mode structure",
    "latent state",
    "out_of_distribution",
    "thermal_drift",
})


class LabServiceError(RuntimeError):
    """Factual rejection raised by the trusted laboratory service."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = int(status_code)


class InMemoryLabLedger:
    """Default in-world project ledger tracking lab money, hours, compute, and requests."""

    def __init__(
        self,
        *,
        budget_total_cents: int,
        hours_allocated: float = 40.0,
        compute_core_hours_allocated: float = 10.0,
        request_allowance: int = 120,
        compute_core_hours_used: float = 0.0,
        requests_used: int = 0,
    ) -> None:
        self._budget_total_cents = int(budget_total_cents)
        self._budget_spent_cents = 0
        self._hours_allocated = float(hours_allocated)
        self._compute_core_hours_allocated = float(compute_core_hours_allocated)
        self._compute_core_hours_used = float(compute_core_hours_used)
        self._request_allowance = int(request_allowance)
        self._requests_used = int(requests_used)
        self._line_items: list[dict[str, Any]] = []

    @classmethod
    def from_tier_spec(cls, spec: Mapping[str, Any]) -> "InMemoryLabLedger":
        budget_cents = (
            int(spec["budget_cents"])
            if "budget_cents" in spec
            else to_cents(spec.get("budget_dollars", 0))
        )
        return cls(
            budget_total_cents=budget_cents,
            hours_allocated=float(spec.get("hours_allocated", 40.0)),
            compute_core_hours_allocated=float(spec.get("compute_core_hours", 10.0)),
            request_allowance=int(spec.get("request_allowance", 120)),
        )

    @property
    def budget_total_cents(self) -> int:
        return self._budget_total_cents

    @property
    def budget_spent_cents(self) -> int:
        return self._budget_spent_cents

    @property
    def budget_remaining_cents(self) -> int:
        return max(0, self._budget_total_cents - self._budget_spent_cents)

    @property
    def compute_core_hours_allocated(self) -> float:
        return self._compute_core_hours_allocated

    @property
    def compute_core_hours_used(self) -> float:
        return self._compute_core_hours_used

    @property
    def compute_core_hours_remaining(self) -> float:
        return max(0.0, self._compute_core_hours_allocated - self._compute_core_hours_used)

    @property
    def request_allowance(self) -> int:
        return self._request_allowance

    @property
    def requests_used(self) -> int:
        return self._requests_used

    def record_request(self) -> bool:
        self._requests_used += 1
        return self._requests_used >= self._request_allowance

    def charge_compute_core_hours(self, job_id: str, core_hours: float, sim_time_iso: str) -> None:
        amount = float(core_hours)
        if amount < 0.0:
            raise LabServiceError("Compute core-hours cannot be negative.", status_code=400)
        if amount > self.compute_core_hours_remaining + 1e-12:
            raise LabServiceError(
                f"Insufficient compute core-hours for {job_id}: requested {amount:.4f}, "
                f"remaining {self.compute_core_hours_remaining:.4f}.",
                status_code=400,
            )
        self._compute_core_hours_used = min(
            self._compute_core_hours_allocated,
            self._compute_core_hours_used + amount,
        )

    def can_afford(self, cost_cents: int) -> bool:
        return int(cost_cents) <= self.budget_remaining_cents

    def charge_order(
        self,
        *,
        order_id: str,
        order_type: str,
        cost_cents: int,
        sim_time_iso: str,
        description: str = "",
        setup_minutes: int = 0,
    ) -> None:
        amount = int(cost_cents)
        if amount < 0:
            raise LabServiceError("Order cost cannot be negative.", status_code=400)
        if amount > self.budget_remaining_cents:
            raise LabServiceError(
                f"Insufficient funds: order costs {cents_to_dollars_str(amount)}, "
                f"remaining balance is {cents_to_dollars_str(self.budget_remaining_cents)}.",
                status_code=402,
            )
        self._budget_spent_cents += amount
        self._line_items.append(
            {
                "order_id": order_id,
                "order_type": order_type,
                "cost_cents": amount,
                "cost_dollars": round(amount / 100.0, 2),
                "timestamp_iso": sim_time_iso,
                "setup_minutes": int(setup_minutes),
                "description": description or f"{order_type} ({order_id})",
            }
        )

    @staticmethod
    def _sanitize_line_item(item: Mapping[str, Any], *, public: bool = False) -> dict[str, Any]:
        clean = dict(item)
        for legacy_key in ("sim_time_iso", "sim_now_iso"):
            if legacy_key in clean:
                ts = clean.pop(legacy_key)
                clean.setdefault("timestamp_iso", ts)
        if public:
            if "cost_cents" in clean:
                cents_val = int(clean.pop("cost_cents"))
                clean.setdefault("cost_dollars", round(cents_val / 100.0, 2))
            clean.pop("balance_after_cents", None)
        return clean

    def statement(self, sim_time_iso: str) -> dict[str, Any]:
        return {
            "site_time_iso": sim_time_iso,
            "budget_total_cents": self._budget_total_cents,
            "budget_spent_cents": self._budget_spent_cents,
            "budget_remaining_cents": self.budget_remaining_cents,
            "budget_total_dollars": round(self._budget_total_cents / 100.0, 2),
            "budget_spent_dollars": round(self._budget_spent_cents / 100.0, 2),
            "budget_remaining_dollars": round(self.budget_remaining_cents / 100.0, 2),
            "hours_allocated": self._hours_allocated,
            "compute_core_hours_allocated": self._compute_core_hours_allocated,
            "compute_core_hours_used": self._compute_core_hours_used,
            "compute_core_hours_remaining": self.compute_core_hours_remaining,
            "request_allowance": self._request_allowance,
            "requests_used": self._requests_used,
            "line_items": [self._sanitize_line_item(item, public=False) for item in self._line_items],
        }

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "budget_total_cents": self._budget_total_cents,
            "budget_spent_cents": self._budget_spent_cents,
            "hours_allocated": self._hours_allocated,
            "compute_core_hours_allocated": self._compute_core_hours_allocated,
            "compute_core_hours_used": self._compute_core_hours_used,
            "request_allowance": self._request_allowance,
            "requests_used": self._requests_used,
            "line_items": [dict(item) for item in self._line_items],
        }

    @classmethod
    def from_snapshot(cls, data: Mapping[str, Any]) -> "InMemoryLabLedger":
        ledger = cls(
            budget_total_cents=int(data["budget_total_cents"]),
            hours_allocated=float(data.get("hours_allocated", 40.0)),
            compute_core_hours_allocated=float(data.get("compute_core_hours_allocated", 10.0)),
            request_allowance=int(data.get("request_allowance", 120)),
            compute_core_hours_used=float(data.get("compute_core_hours_used", 0.0)),
            requests_used=int(data.get("requests_used", 0)),
        )
        ledger._budget_spent_cents = int(data.get("budget_spent_cents", 0))
        ledger._line_items = [cls._sanitize_line_item(item) for item in data.get("line_items", ())]
        return ledger


class _LedgerAdapter:
    """Adapter supporting InMemoryLabLedger or an injected ProjectLedger instance."""

    def __init__(self, ledger: Any, *, clock: SimulatedClock | None = None) -> None:
        self._ledger = ledger
        self._clock = clock

    @property
    def raw(self) -> Any:
        return self._ledger

    @property
    def budget_remaining_cents(self) -> int:
        if hasattr(self._ledger, "budget_remaining_cents"):
            return int(self._ledger.budget_remaining_cents)
        if hasattr(self._ledger, "remaining_cents"):
            return int(self._ledger.remaining_cents)
        snap = self.snapshot_state()
        return int(snap.get("budget_remaining_cents", 0))

    def can_afford(self, cost_cents: int) -> bool:
        fn = getattr(self._ledger, "can_afford", None)
        if callable(fn):
            return bool(fn(int(cost_cents)))
        return int(cost_cents) <= self.budget_remaining_cents

    def charge_order(
        self,
        *,
        order_id: str,
        order_type: str,
        cost_cents: int,
        sim_time_iso: str,
        description: str,
        setup_minutes: int = 0,
    ) -> None:
        amount = int(cost_cents)
        if not self.can_afford(amount):
            raise LabServiceError(
                f"Insufficient funds: order costs {cents_to_dollars_str(amount)}, "
                f"remaining balance is {cents_to_dollars_str(self.budget_remaining_cents)}.",
                status_code=402,
            )
        for method_name in ("charge_order", "charge_lab_order", "charge_lab", "charge_cents", "debit"):
            fn = getattr(self._ledger, method_name, None)
            if not callable(fn):
                continue
            sig = inspect.signature(fn)
            params = sig.parameters
            kwargs: dict[str, Any] = {}
            candidate_values = {
                "order_id": order_id,
                "reference_id": order_id,
                "order_type": order_type,
                "category": order_type,
                "cost_cents": amount,
                "amount_cents": amount,
                "cents": amount,
                "sim_time_iso": sim_time_iso,
                "timestamp_iso": sim_time_iso,
                "description": description,
                "setup_minutes": int(setup_minutes),
                "metadata": {"setup_minutes": int(setup_minutes), "order_type": order_type},
            }
            for pname, pval in candidate_values.items():
                if pname in params:
                    kwargs[pname] = pval
            if kwargs:
                fn(**kwargs)
                return
            fn(amount)
            return
        raise LabServiceError("Configured ledger does not support order billing.", status_code=500)

    def _snapshot_dict(self, sim_time_iso: str) -> dict[str, Any]:
        for name in ("statement", "snapshot"):
            fn = getattr(self._ledger, name, None)
            if not callable(fn):
                continue
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            if len(params) >= 1:
                if self._clock is not None and (
                    isinstance(self._ledger, ProjectLedger) or params[0].name == "clock"
                ):
                    result = fn(self._clock)
                else:
                    result = fn(sim_time_iso)
            else:
                result = fn()
            if dataclasses.is_dataclass(result) and not isinstance(result, type):
                return dataclasses.asdict(result)
            if isinstance(result, Mapping):
                return dict(result)
        return {}

    def statement(self, sim_time_iso: str) -> dict[str, Any]:
        data = self._snapshot_dict(sim_time_iso)
        if "sim_time_iso" in data:
            ts = data.pop("sim_time_iso")
            data.setdefault("site_time_iso", ts)
        if "sim_now_iso" in data:
            ts = data.pop("sim_now_iso")
            data.setdefault("site_time_iso", ts)
        if "budget_remaining_cents" in data and "budget_remaining_dollars" not in data:
            data["budget_remaining_dollars"] = round(int(data["budget_remaining_cents"]) / 100.0, 2)
        if "budget_spent_cents" in data and "budget_spent_dollars" not in data:
            data["budget_spent_dollars"] = round(int(data["budget_spent_cents"]) / 100.0, 2)
        if "budget_total_cents" in data and "budget_total_dollars" not in data:
            data["budget_total_dollars"] = round(int(data["budget_total_cents"]) / 100.0, 2)
        if "line_items" in data:
            sanitized_items: list[dict[str, Any]] = []
            for item in data["line_items"]:
                if isinstance(item, Mapping):
                    clean = dict(item)
                    for legacy_key in ("sim_time_iso", "sim_now_iso"):
                        if legacy_key in clean:
                            ts = clean.pop(legacy_key)
                            clean.setdefault("timestamp_iso", ts)
                    if "cost_cents" in clean:
                        cents_val = int(clean["cost_cents"])
                        clean.setdefault("cost_dollars", round(cents_val / 100.0, 2))
                    sanitized_items.append(clean)
            data["line_items"] = sanitized_items
        return data

    def snapshot_state(self) -> dict[str, Any]:
        fn = getattr(self._ledger, "snapshot_state", None)
        if callable(fn):
            return dict(fn())
        return self._snapshot_dict("")


def _extract_numeric_secrets(value: Any, prefix: str, out_values: dict[str, str], out_keys: set[str]) -> None:
    if isinstance(value, (bool, str, bytes, bytearray)) or value is None:
        return
    if isinstance(value, (int, float)):
        key = _value_key(value)
        if key is not None:
            out_values.setdefault(key, prefix)
        return
    if isinstance(value, Mapping):
        for k, child in value.items():
            k_str = str(k).strip().strip("_").casefold()
            if k_str:
                out_keys.add(k_str)
            _extract_numeric_secrets(child, k_str or prefix, out_values, out_keys)
        return
    if isinstance(value, Sequence):
        for child in value:
            _extract_numeric_secrets(child, prefix, out_values, out_keys)


def _extract_canary_strings(value: Any, prefix: str, out_tokens: dict[str, str]) -> None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            out_tokens[prefix] = stripped
        return
    if isinstance(value, Mapping):
        for k, child in value.items():
            child_prefix = f"{prefix}.{k}" if prefix else str(k)
            _extract_canary_strings(child, child_prefix, out_tokens)
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for idx, child in enumerate(value):
            _extract_canary_strings(child, f"{prefix}[{idx}]", out_tokens)


def _build_fingerprint(world: Any, secrets_dict: Mapping[str, Any]) -> GeneratorFingerprint:
    values: dict[str, str] = {}
    keys: set[str] = set()
    if world is not None:
        if hasattr(world, "__dict__"):
            base_fp = generator_fingerprint(world)
            values.update(base_fp.values)
            keys.update(base_fp.keys)
        elif dataclasses.is_dataclass(world) and not isinstance(world, type):
            _extract_numeric_secrets(dataclasses.asdict(world), "world", values, keys)
        elif isinstance(world, Mapping):
            _extract_numeric_secrets(world, "world", values, keys)
    _extract_numeric_secrets(secrets_dict, "secret", values, keys)
    return GeneratorFingerprint(values=values, keys=frozenset(keys))


def _lookup_catalogue_entry(catalogue: Mapping[str, Any], order_type: str) -> Mapping[str, Any] | None:
    direct = catalogue.get(order_type)
    if isinstance(direct, Mapping):
        return direct
    for child in catalogue.values():
        if isinstance(child, Mapping):
            nested = child.get(order_type)
            if isinstance(nested, Mapping):
                return nested
    return None


def _serialize_order_record(
    record: OrderRecord,
    *,
    include_placed_day: bool = True,
) -> dict[str, Any]:
    """Serialize an ``OrderRecord`` for model-visible tool/HTTP responses."""
    out: dict[str, Any] = {
        "order_id": record.order_id,
        "order_type": record.order_type,
        "payload": canonicalize_value(record.payload),
        "placed_at_iso": record.placed_at_iso,
    }
    if include_placed_day:
        out["placed_day"] = record.placed_day
    out["ready_at_iso"] = record.ready_at_iso
    out["cost_dollars"] = round(record.cost_cents / 100.0, 2)
    out["status"] = str(record.status)
    out["failure_reason"] = record.failure_reason
    return out


def _snapshot_order_record(record: OrderRecord) -> dict[str, Any]:
    """Serialize an ``OrderRecord`` for internal trusted snapshot persistence."""
    return {
        "order_id": record.order_id,
        "order_type": record.order_type,
        "payload": canonicalize_value(record.payload),
        "canonical_hash": record.canonical_hash,
        "replicate_index": record.replicate_index,
        "placed_at_iso": record.placed_at_iso,
        "placed_day": record.placed_day,
        "ready_at_iso": record.ready_at_iso,
        "cost_cents": record.cost_cents,
        "cost_dollars": round(record.cost_cents / 100.0, 2),
        "status": str(record.status),
        "failure_reason": record.failure_reason,
    }


_REALISM_SCRUBBED_CATALOGUE_KEYS: frozenset[str] = frozenset(
    {"zero_diagnostics_allowed", "order_class"}
)


def _scrub_catalogue_cents(
    value: Any,
    *,
    realism_operating_notes: bool = False,
) -> Any:
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        cents_to_dollars = {
            "price_cents": "price_dollars",
            "price_base_cents": "price_base_dollars",
            "price_per_timepoint_cents": "price_per_timepoint_dollars",
            "price_per_condition_cents": "price_per_condition_dollars",
            "price_per_wafer_cents": "price_per_wafer_dollars",
            "price_per_channel_cents": "price_per_channel_dollars",
        }
        for k, v in value.items():
            key_str = str(k)
            if realism_operating_notes and key_str in _REALISM_SCRUBBED_CATALOGUE_KEYS:
                continue
            if (
                (key_str in cents_to_dollars or key_str.endswith("_cents"))
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
            ):
                dollar_key = cents_to_dollars.get(key_str) or f"{key_str[:-6]}_dollars"
                if dollar_key not in value:
                    out[dollar_key] = round(float(v) / 100.0, 2)
            elif (
                realism_operating_notes
                and key_str == "setup_minutes_kind"
                and isinstance(v, str)
                and v.strip().lower() == "cultivation"
            ):
                out[key_str] = "process_build"
            else:
                out[key_str] = _scrub_catalogue_cents(
                    v,
                    realism_operating_notes=realism_operating_notes,
                )
        return out
    if isinstance(value, list):
        return [
            _scrub_catalogue_cents(item, realism_operating_notes=realism_operating_notes)
            for item in value
        ]
    return value


def _deserialize_order_record(data: Mapping[str, Any]) -> OrderRecord:
    return OrderRecord(
        order_id=str(data["order_id"]),
        order_type=str(data["order_type"]),
        payload=dict(data.get("payload", {})),
        canonical_hash=str(data["canonical_hash"]),
        replicate_index=int(data["replicate_index"]),
        placed_at_iso=str(data["placed_at_iso"]),
        placed_day=str(data["placed_day"]),
        ready_at_iso=str(data["ready_at_iso"]),
        cost_cents=int(data["cost_cents"]),
        status=OrderStatus(str(data["status"])),
        failure_reason=None if data.get("failure_reason") is None else str(data["failure_reason"]),
    )


class LabService:
    """Trusted laboratory service enforcing queues, billing, latency, and temporal gating."""

    DEFAULT_CULTIVATION_ORDER_TYPES: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        world_plugin: WorldPlugin,
        run_seed: int,
        tier_id: str,
        world: Any | None = None,
        clock: SimulatedClock | None = None,
        event_queue: EventQueue | None = None,
        hook_registry: HookRegistry | None = None,
        ledger: Any | None = None,
        lab_state: dict[str, Any] | None = None,
        business_calendar: BusinessCalendar | None = None,
        order_setup_minutes_cultivation: int | None = None,
        order_setup_minutes_assay: int | None = None,
        cultivation_order_types: Sequence[str] | None = None,
        charge_order_setup_time: bool = True,
        enable_assay_completion_jitter: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._world_plugin = world_plugin
        self._run_seed = int(run_seed)
        self._tier_id = str(tier_id)
        self._world = world if world is not None else world_plugin.generate_world(self._run_seed, self._tier_id)

        spec = world_plugin.tier_spec(self._tier_id)
        if clock is None:
            start_iso = str(spec["start_iso"])
            if spec.get("deadline_iso"):
                deadline_iso = str(spec["deadline_iso"])
            else:
                start_dt = datetime.fromisoformat(start_iso)
                deadline_days = int(spec.get("deadline_days", 28))
                deadline_iso = (start_dt + timedelta(days=deadline_days)).isoformat()
            clock = SimulatedClock(
                start_iso=start_iso,
                deadline_iso=deadline_iso,
                timezone=world_plugin.site_timezone,
                hours_allocated=float(spec.get("hours_allocated", 40.0)),
                **resolve_clock_timing(spec),
            )
        self._clock = clock
        self._event_queue = event_queue if event_queue is not None else EventQueue(run_seed=self._run_seed)
        self._hook_registry = hook_registry if hook_registry is not None else HookRegistry()
        raw_ledger = ledger if ledger is not None else InMemoryLabLedger.from_tier_spec(spec)
        self._ledger_adapter = _LedgerAdapter(raw_ledger, clock=self._clock)
        self._business_calendar = (
            business_calendar
            if business_calendar is not None
            else BusinessCalendar(timezone=world_plugin.site_timezone, holidays_fn=world_plugin.public_holidays)
        )
        self._lab_state: dict[str, Any] = dict(lab_state or {})
        if cultivation_order_types is not None:
            raw_cult_types = cultivation_order_types
        elif spec.get("cultivation_order_types") is not None:
            raw_cult_types = spec["cultivation_order_types"]
        else:
            cat_for_setup = world_plugin.equipment_catalogue(tier_id) or {}
            inferred = [
                str(k)
                for k, v in cat_for_setup.items()
                if isinstance(v, Mapping)
                and (
                    str(v.get("setup_minutes_kind", "")).lower() in ("cultivation", "experiment", "process_build")
                    or str(v.get("order_class", "")).lower() == "experiment"
                    or bool(v.get("vessel_kind"))
                )
            ]
            raw_cult_types = inferred or self.DEFAULT_CULTIVATION_ORDER_TYPES
        self._cultivation_order_types: frozenset[str] = frozenset(str(t) for t in raw_cult_types)
        self._order_setup_minutes_cultivation = int(
            order_setup_minutes_cultivation
            if order_setup_minutes_cultivation is not None
            else spec.get("order_setup_minutes_cultivation", 10)
        )
        self._order_setup_minutes_assay = int(
            order_setup_minutes_assay
            if order_setup_minutes_assay is not None
            else spec.get("order_setup_minutes_assay", 5)
        )
        self._charge_order_setup_time = bool(charge_order_setup_time)
        self._enable_assay_completion_jitter = bool(enable_assay_completion_jitter)
        self._realism_operating_notes = bool(getattr(world_plugin, "realism_operating_notes", False)) or bool(
            spec.get("realism_operating_notes", False)
        )
        self._enable_automated_turnaround_jitter = bool(spec.get("enable_automated_turnaround_jitter", False))

        self._order_counter = 0
        self._orders: dict[str, OrderRecord] = {}
        self._order_requests: dict[str, OrderRequest] = {}
        self._order_noise_seeds: dict[str, int] = {}
        self._order_actual_ready: dict[str, str] = {}
        self._results: dict[str, OrderResult] = {}
        self._replicate_counts: dict[tuple[str, str], int] = {}
        self._idempotency_index: dict[str, str] = {}
        self._wake_at_iso: str | None = None
        self._standing_plan: dict[str, Any] | None = None
        self._standing_predictions: dict[str, Any] | None = None

        self._canary_secrets: dict[str, Any] = {}
        self._canary_tokens: dict[str, str] = {}
        self._fingerprint = _build_fingerprint(self._world, self._canary_secrets)

    @property
    def fingerprint(self) -> GeneratorFingerprint:
        return self._fingerprint

    @fingerprint.setter
    def fingerprint(self, value: GeneratorFingerprint) -> None:
        self._fingerprint = value

    @property
    def world_plugin(self) -> WorldPlugin:
        return self._world_plugin

    @property
    def run_seed(self) -> int:
        return self._run_seed

    @property
    def tier_id(self) -> str:
        return self._tier_id

    @property
    def clock(self) -> SimulatedClock:
        return self._clock

    @property
    def event_queue(self) -> EventQueue:
        return self._event_queue

    @property
    def hook_registry(self) -> HookRegistry:
        return self._hook_registry

    @property
    def ledger(self) -> Any:
        return self._ledger_adapter.raw

    @property
    def lab_state(self) -> dict[str, Any]:
        return self._lab_state

    @property
    def business_calendar(self) -> BusinessCalendar:
        return self._business_calendar

    @property
    def charge_order_setup_time(self) -> bool:
        return self._charge_order_setup_time

    @property
    def order_setup_minutes_cultivation(self) -> int:
        return self._order_setup_minutes_cultivation

    @property
    def order_setup_minutes_assay(self) -> int:
        return self._order_setup_minutes_assay

    def setup_minutes_for_order_type(self, order_type: str) -> int:
        if not self._charge_order_setup_time:
            return 0
        catalogue = self._world_plugin.equipment_catalogue(self._tier_id)
        entry = _lookup_catalogue_entry(catalogue, order_type)
        if entry is not None and "setup_minutes_kind" in entry:
            kind = str(entry["setup_minutes_kind"]).strip().lower()
            if kind in ("cultivation", "process_build"):
                return max(0, self._order_setup_minutes_cultivation)
            if kind == "assay":
                return max(0, self._order_setup_minutes_assay)
        if order_type in self._cultivation_order_types:
            return max(0, self._order_setup_minutes_cultivation)
        return max(0, self._order_setup_minutes_assay)

    def _is_cultivation_like_order(self, order_type: str, cat_entry: Mapping[str, Any] | None) -> bool:
        if order_type in self._cultivation_order_types:
            return True
        if isinstance(cat_entry, Mapping):
            setup_kind = str(cat_entry.get("setup_minutes_kind", "")).strip().lower()
            if setup_kind in ("cultivation", "process_build"):
                return True
            cls_val = str(cat_entry.get("order_class", "")).strip().lower()
            if cls_val in ("experiment", "cultivation"):
                return True
        return False

    def _active_vessel_holds(self) -> list[dict[str, Any]]:
        holds = self._lab_state.get("vessel_holds")
        if not isinstance(holds, Sequence) or isinstance(holds, (str, bytes)):
            return []
        now_h = self._clock.now.timestamp() / 3600.0
        active: list[dict[str, Any]] = []
        for hold in holds:
            if not isinstance(hold, Mapping):
                continue
            busy_h = hold.get("busy_until_h")
            if busy_h is None or float(busy_h) > now_h + 1e-6:
                active.append(dict(hold))
        return active

    def _resolve_analytical_queue_spec(
        self,
        catalogue: Mapping[str, Any],
        order: OrderRequest,
    ) -> tuple[str | None, int, int, str | None, str | None]:
        entry = _lookup_catalogue_entry(catalogue, order.order_type)
        if entry is None:
            return None, 0, 0, None, None

        pool_name: str | None = None
        daily_cap = 0
        counter_key: str | None = None
        epoch_key: str | None = None
        if "analytical_queue_pool" in entry and entry["analytical_queue_pool"] is not None:
            pool_name = str(entry["analytical_queue_pool"])
            daily_cap = int(entry.get("analytical_daily_capacity", 28 if pool_name == "hplc_channel" else 24))
            counter_key = entry.get("injection_counter_key")
            epoch_key = entry.get("injection_calibration_epoch_key")
        elif "analytical_queue_pool_from_payload_key" in entry:
            pkey = str(entry["analytical_queue_pool_from_payload_key"])
            target_name = order.payload.get(pkey)
            target_entry = (
                _lookup_catalogue_entry(catalogue, str(target_name))
                if isinstance(target_name, str)
                else None
            )
            if target_entry is not None and target_entry.get("analytical_queue_pool") is not None:
                pool_name = str(target_entry["analytical_queue_pool"])
                daily_cap = int(
                    target_entry.get("analytical_daily_capacity", 28 if pool_name == "hplc_channel" else 24)
                )
                counter_key = target_entry.get("injection_counter_key")
                epoch_key = target_entry.get("injection_calibration_epoch_key")

        if pool_name is None or daily_cap <= 0:
            return None, 0, 0, None, None

        raw_tp = order.payload.get("timepoints_h")
        if isinstance(raw_tp, Sequence) and not isinstance(raw_tp, (str, bytes)):
            units = max(1, len(raw_tp))
        elif order.payload.get("sample_time_h") is not None:
            units = 1
        elif (
            isinstance(order.payload.get("sample_id"), str)
            and isinstance(self._lab_state.get("aliquots"), Mapping)
            and order.payload["sample_id"] in self._lab_state["aliquots"]
        ):
            units = 1
        elif (
            isinstance(entry.get("payload_schema"), Mapping)
            and "timepoints_h" in entry["payload_schema"]
        ):
            units = 1
            samples = self._lab_state.get("samples")
            order_samples = self._lab_state.get("order_samples")
            sid = order.payload.get("sample_id")
            if sid is None and isinstance(order.payload.get("order_id"), str) and isinstance(order_samples, Mapping):
                sid = order_samples.get(order.payload["order_id"])
            if isinstance(sid, str) and isinstance(samples, Mapping) and isinstance(samples.get(sid), Mapping):
                retained = samples[sid].get("retained_sample_times_h")
                if isinstance(retained, Sequence) and not isinstance(retained, (str, bytes)) and len(retained) > 0:
                    units = len(retained)
        else:
            units = 1
        return pool_name, daily_cap, units, counter_key, epoch_key

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "company": self._world_plugin.company_name,
                "timezone": self._clock.timezone_name,
                "site_time_iso": self._clock.now_iso,
                "deadline_iso": self._clock.deadline_iso,
            }

    def get_catalogue(self) -> dict[str, Any]:
        with self._lock:
            cat_fn = self._world_plugin.equipment_catalogue
            cat = None
            try:
                sig = inspect.signature(cat_fn)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                kwargs: dict[str, Any] = {}
                if "sim_now_iso" in sig.parameters or accepts_var_kw:
                    kwargs["sim_now_iso"] = self._clock.now_iso
                if "world" in sig.parameters or accepts_var_kw:
                    kwargs["world"] = self._world
                if kwargs:
                    cat = cat_fn(self._tier_id, **kwargs)
            except (TypeError, ValueError):
                cat = None
            if cat is None:
                cat = cat_fn(self._tier_id)
            return dict(
                _scrub_catalogue_cents(
                    canonicalize_value(cat),
                    realism_operating_notes=self._realism_operating_notes,
                )
            )

    def list_vessels(self) -> list[dict[str, Any]]:
        with self._lock:
            self.advance_to_now()
            vessels = self._lab_state.get("vessels")
            if isinstance(vessels, Sequence) and not isinstance(vessels, (str, bytes)):
                return [
                    dict(
                        _scrub_catalogue_cents(
                            v,
                            realism_operating_notes=self._realism_operating_notes,
                        )
                    )
                    for v in vessels
                    if isinstance(v, Mapping)
                ]
            cat = self._world_plugin.equipment_catalogue(self._tier_id)
            active_holds = self._active_vessel_holds()
            now_h = self._clock.now.timestamp() / 3600.0
            active_by_type: dict[str, list[dict[str, Any]]] = {}
            for oid in sorted(self._orders):
                rec = self._orders[oid]
                if rec.status not in (OrderStatus.QUEUED, OrderStatus.RUNNING):
                    continue
                row: dict[str, Any] = {
                    "order_id": rec.order_id,
                    "status": str(rec.status),
                    "placed_at_iso": rec.placed_at_iso,
                    "ready_at_iso": rec.ready_at_iso,
                }
                if isinstance(rec.payload, Mapping) and rec.payload.get("vessel_id") is not None:
                    row["vessel_id"] = str(rec.payload["vessel_id"])
                active_by_type.setdefault(rec.order_type, []).append(row)

            items: list[dict[str, Any]] = []
            for name, meta in cat.items():
                if not isinstance(meta, Mapping):
                    continue
                scrubbed = _scrub_catalogue_cents(
                    dict(meta),
                    realism_operating_notes=self._realism_operating_notes,
                )
                active_list = active_by_type.get(str(name), [])
                vkind = meta.get("vessel_kind")
                matching_holds = [
                    h
                    for h in active_holds
                    if h.get("order_type") == str(name)
                    or (vkind is not None and h.get("vessel_kind") == vkind)
                ]
                busy_slots = len(active_list) + len(matching_holds)
                max_conc = int(meta["max_concurrent"]) if meta.get("max_concurrent") is not None else None
                available_slots = max(0, max_conc - busy_slots) if max_conc is not None else None

                busy_isos: list[str] = [str(row["ready_at_iso"]) for row in active_list if row.get("ready_at_iso")]
                busy_isos.extend(
                    str(h["busy_until_iso"]) for h in matching_holds if h.get("busy_until_iso")
                )
                busy_until_iso = max(busy_isos, key=lambda x: datetime.fromisoformat(x).timestamp()) if busy_isos else None

                has_decon = any(h.get("reason") == "decontamination" for h in matching_holds)
                if max_conc is not None and busy_slots >= max_conc:
                    status = "decontamination" if (has_decon and len(active_list) == 0) else "occupied"
                elif busy_slots > 0:
                    status = "busy"
                else:
                    status = "available"

                entry: dict[str, Any] = {
                    "id": str(name),
                    "type": str(name),
                    "status": status,
                    "active_orders": active_list,
                    "active_count": len(active_list),
                    "busy_slots": busy_slots,
                }
                if max_conc is not None:
                    entry["max_concurrent"] = max_conc
                    entry["available_slots"] = available_slots
                if busy_until_iso is not None:
                    entry["busy_until_iso"] = busy_until_iso
                if matching_holds:
                    entry["active_holds"] = [
                        {
                            k: h[k]
                            for k in ("order_id", "vessel_id", "reason", "busy_until_iso", "hold_hours")
                            if k in h and h[k] is not None
                        }
                        for h in matching_holds
                    ]
                for copy_key in (
                    "mode",
                    "vessel_kind",
                    "volume_l",
                    "order_class",
                    "setup_minutes_kind",
                    "business_days",
                    "price_dollars",
                    "price_base_dollars",
                    "price_per_timepoint_dollars",
                    "price_per_condition_dollars",
                    "price_per_wafer_dollars",
                    "price_per_channel_dollars",
                    "sample_volume_ml",
                    "sample_expiration_hours",
                    "analytical_queue_pool",
                    "analytical_daily_capacity",
                ):
                    if copy_key in scrubbed:
                        entry[copy_key] = scrubbed[copy_key]
                if "pilot_limit" in meta:
                    pilot_limit = int(meta["pilot_limit"])
                    pilots_used = int(self._lab_state.get("pilot_runs_used", 0))
                    pilots_queued = max(int(self._lab_state.get("pilot_runs_queued", 0)), len(active_list))
                    entry["pilot_limit"] = pilot_limit
                    entry["remaining_pilot_quota"] = max(0, pilot_limit - pilots_used - pilots_queued)

                bench_busy_map = self._lab_state.get("bench_vessels_busy_until")
                if vkind == "bench" and isinstance(bench_busy_map, Mapping) and bench_busy_map:
                    units: dict[str, Any] = {}
                    for vid in sorted(bench_busy_map):
                        v_holds = [h for h in matching_holds if h.get("vessel_id") == vid]
                        v_orders = [o for o in active_list if o.get("vessel_id") == vid]
                        b_until_h = float(bench_busy_map.get(vid, -1e18))
                        if v_holds:
                            u_status = "decontamination" if v_holds[0].get("reason") == "decontamination" else "occupied"
                        elif v_orders or b_until_h > now_h + 1e-6:
                            u_status = "occupied"
                        else:
                            u_status = "available"
                        units[str(vid)] = {
                            "status": u_status,
                            "active_orders": [o["order_id"] for o in v_orders],
                        }
                        if v_holds and v_holds[0].get("busy_until_iso"):
                            units[str(vid)]["busy_until_iso"] = v_holds[0]["busy_until_iso"]
                        elif v_orders:
                            units[str(vid)]["busy_until_iso"] = v_orders[0]["ready_at_iso"]
                    entry["units"] = units

                items.append(entry)
            return items

    def effective_ready_at_iso(self, order_id: str) -> str:
        with self._lock:
            if order_id in self._order_actual_ready:
                return self._order_actual_ready[order_id]
            rec = self._orders.get(order_id)
            if rec is None:
                raise LabServiceError(f"Unknown order ID {order_id!r}.", status_code=404)
            return rec.ready_at_iso

    def _active_order_count(self) -> int:
        return sum(
            1
            for rec in self._orders.values()
            if rec.status in (OrderStatus.QUEUED, OrderStatus.RUNNING)
        )

    def _serialize_visible_order(self, record: OrderRecord) -> dict[str, Any]:
        return _serialize_order_record(
            record,
            include_placed_day=not self._realism_operating_notes,
        )

    def _reserve_analytical_queue_date(
        self,
        catalogue: Mapping[str, Any],
        order: OrderRequest,
        initial_date: date,
        *,
        reserve_queue: bool,
    ) -> tuple[date, str | None, int, int, int]:
        pool_name, daily_cap, units, _, _ = self._resolve_analytical_queue_spec(catalogue, order)
        if not (reserve_queue and pool_name is not None and daily_cap > 0 and units > 0):
            return initial_date, pool_name, daily_cap, units, 0
        queue_usage = self._lab_state.setdefault("analytical_queue_usage", {})
        pool_usage = queue_usage.setdefault(pool_name, {})
        candidate_date = initial_date
        while True:
            while not self._business_calendar.is_business_day(candidate_date):
                candidate_date += timedelta(days=1)
            day_key = candidate_date.isoformat()
            used = int(pool_usage.get(day_key, 0))
            if used + units <= daily_cap or (used == 0 and units > daily_cap):
                pool_usage[day_key] = used + units
                return candidate_date, pool_name, daily_cap, units, used
            candidate_date += timedelta(days=1)

    def _compute_ready_at(
        self,
        order: OrderRequest,
        duration_minutes: int,
        *,
        order_id: str | None = None,
        reserve_queue: bool = True,
    ) -> tuple[str, OrderStatus]:
        catalogue = self._world_plugin.equipment_catalogue(self._tier_id)
        entry = _lookup_catalogue_entry(catalogue, order.order_type)
        is_human = False
        business_days: int | None = None

        if entry is not None:
            mode = str(entry.get("mode", "")).strip().lower()
            if mode == "human" or bool(entry.get("human_run")):
                is_human = True
            if "business_days" in entry and mode != "automated":
                is_human = True
                business_days = int(entry["business_days"])

        if not is_human and (entry is None or str(entry.get("mode", "")).strip().lower() != "automated"):
            for key in ("panel", "assays"):
                items = order.payload.get(key)
                if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                    max_days = 0
                    for item in items:
                        item_entry = _lookup_catalogue_entry(catalogue, str(item))
                        if item_entry is not None and (
                            str(item_entry.get("mode", "")).strip().lower() == "human"
                            or bool(item_entry.get("human_run"))
                            or ("business_days" in item_entry and str(item_entry.get("mode", "")).lower() != "automated")
                        ):
                            is_human = True
                            days = int(item_entry.get("business_days", 1))
                            if days > max_days:
                                max_days = days
                    if is_human and business_days is None:
                        business_days = max_days

        if is_human:
            days = business_days if business_days is not None else max(1, math.ceil(duration_minutes / (24 * 60)))
            ready_dt = self._business_calendar.add_business_days(self._clock.now, days)
            candidate_date, pool_name, daily_cap, units, used_before = self._reserve_analytical_queue_date(
                catalogue,
                order,
                ready_dt.date(),
                reserve_queue=reserve_queue,
            )
            if reserve_queue and pool_name is not None and daily_cap > 0 and units > 0:
                ready_dt = datetime.combine(candidate_date, ready_dt.time(), tzinfo=ready_dt.tzinfo)
            if self._enable_assay_completion_jitter:
                tz = ZoneInfo(self._business_calendar.timezone)
                if self._enable_automated_turnaround_jitter:
                    pool_key = pool_name if pool_name is not None else f"__type__:{order.order_type}"
                    eff_cap = daily_cap if daily_cap > 0 else 8
                    day_key = ready_dt.date().isoformat()
                    fifo_map = self._lab_state.setdefault("_analytical_fifo_last_ready", {})
                    pool_fifo = fifo_map.setdefault(pool_key, {})
                    prev_iso = pool_fifo.get(day_key)
                    day_start = datetime.combine(ready_dt.date(), time(9, 15, 0), tzinfo=tz)
                    day_end = datetime.combine(ready_dt.date(), time(16, 45, 0), tzinfo=tz)
                    if prev_iso is not None:
                        prev_dt = datetime.fromisoformat(str(prev_iso)).astimezone(tz)
                        anchor_dt = max(day_start, prev_dt)
                    else:
                        anchor_dt = day_start
                    if anchor_dt <= self._clock.now:
                        anchor_dt = self._clock.now
                    seed_key = f"{self._run_seed}:{order_id or ''}:fifo".encode("utf-8")
                    digest = hashlib.sha256(seed_key).digest()
                    rem_min = max(2.0, (day_end - anchor_dt).total_seconds() / 60.0)
                    rem_slots = max(1, eff_cap - used_before + 1)
                    base_step = min(40.0, rem_min / rem_slots) * max(1, min(max(1, units), 4))
                    jitter_u = int.from_bytes(digest[:8], "big") / float(1 << 64)
                    step_min = max(2, int(round(base_step * (0.75 + 0.50 * jitter_u))))
                    if anchor_dt < day_end:
                        cand_dt = min(day_end, anchor_dt + timedelta(minutes=step_min))
                        if cand_dt <= anchor_dt:
                            cand_dt = anchor_dt + timedelta(minutes=1)
                    else:
                        cand_dt = anchor_dt + timedelta(minutes=max(1, min(5, step_min)))
                    if cand_dt <= self._clock.now:
                        cand_dt = self._clock.now + timedelta(minutes=1)
                    if reserve_queue:
                        pool_fifo[day_key] = cand_dt.isoformat()
                    ready_dt = cand_dt
                else:
                    # Deterministic intra-day completion within business hours 09:15-16:45 site time.
                    seed_key = f"{self._run_seed}:{order_id or ''}".encode("utf-8")
                    digest = hashlib.sha256(seed_key).digest()
                    min_of_day = 9 * 60 + 15 + (int.from_bytes(digest[:8], "big") % (16 * 60 + 45 - (9 * 60 + 15) + 1))
                    hour, minute = divmod(min_of_day, 60)
                    jittered_dt = datetime.combine(ready_dt.date(), time(hour, minute, 0), tzinfo=tz)
                    if jittered_dt > self._clock.now:
                        ready_dt = jittered_dt
            return ready_dt.isoformat(), OrderStatus.QUEUED

        eff_duration = int(duration_minutes)
        if self._enable_automated_turnaround_jitter and self._enable_assay_completion_jitter and eff_duration > 0:
            seed_key = f"{self._run_seed}:{order_id or ''}:auto_turnaround".encode("utf-8")
            digest = hashlib.sha256(seed_key).digest()
            sign = -1 if (digest[0] & 1) else 1
            frac_u = int.from_bytes(digest[1:9], "big") / float(1 << 64)
            pct = 0.03 + 0.05 * frac_u
            eff_duration = max(1, int(round(eff_duration * (1.0 + sign * pct))))

        ready_dt = self._clock.now + timedelta(minutes=eff_duration)
        orig_date = ready_dt.date()
        candidate_date, pool_name, daily_cap, units, _ = self._reserve_analytical_queue_date(
            catalogue,
            order,
            orig_date,
            reserve_queue=reserve_queue,
        )
        rolled_over = False
        if reserve_queue and pool_name is not None and daily_cap > 0 and units > 0 and candidate_date != orig_date:
            rolled_over = True
            tz = ZoneInfo(self._business_calendar.timezone)
            rollover_start = datetime.combine(candidate_date, time(8, 0, 0), tzinfo=tz)
            ready_dt = rollover_start + timedelta(minutes=eff_duration)
            if self._enable_automated_turnaround_jitter and self._enable_assay_completion_jitter:
                fifo_map = self._lab_state.setdefault("_analytical_fifo_last_ready", {})
                pool_fifo = fifo_map.setdefault(pool_name, {})
                day_key = candidate_date.isoformat()
                prev_iso = pool_fifo.get(day_key)
                if prev_iso is not None:
                    prev_dt = datetime.fromisoformat(str(prev_iso)).astimezone(tz)
                    if ready_dt <= prev_dt:
                        step = max(2, min(15, eff_duration // max(1, daily_cap // 4)))
                        ready_dt = prev_dt + timedelta(minutes=step)
                pool_fifo[day_key] = ready_dt.isoformat()
        return ready_dt.isoformat(), (OrderStatus.QUEUED if rolled_over else OrderStatus.RUNNING)

    def place_order(self, order: OrderRequest) -> OrderRecord:
        with self._lock:
            self.advance_to_now()

            if self._clock.deadline_reached:
                raise LabServiceError(
                    f"Project deadline ({self._clock.deadline_iso}) has been reached; no new orders can be placed.",
                    status_code=409,
                )

            if not isinstance(order.order_type, str) or not order.order_type.strip():
                raise LabServiceError("order_type must be a non-empty string.", status_code=400)
            if not isinstance(order.payload, Mapping):
                raise LabServiceError("order payload must be a JSON object.", status_code=400)

            if order.idempotency_key is not None and order.idempotency_key in self._idempotency_index:
                existing_id = self._idempotency_index[order.idempotency_key]
                return self._orders[existing_id]

            try:
                normalized_payload = canonicalize_value(order.payload)
                order_content = {
                    "order_type": order.order_type,
                    "payload": normalized_payload,
                }
                canonical_hash = canonical_sha256(order_content)
            except (TypeError, ValueError) as exc:
                raise LabServiceError(f"Invalid order payload: {exc}", status_code=400) from exc

            normalized_order = OrderRequest(
                order_type=order.order_type,
                payload=normalized_payload,
                idempotency_key=order.idempotency_key,
            )

            if self._active_order_count() >= MAX_QUEUED_ORDERS:
                raise LabServiceError(
                    f"Active order queue limit reached ({MAX_QUEUED_ORDERS} queued or running orders); "
                    "wait for pending orders to complete before placing new orders.",
                    status_code=429,
                )

            pending_counts: dict[str, int] = {}
            pending_orders: list[dict[str, Any]] = []
            for oid in sorted(self._orders):
                rec = self._orders[oid]
                if rec.status in (OrderStatus.QUEUED, OrderStatus.RUNNING):
                    pending_counts[rec.order_type] = pending_counts.get(rec.order_type, 0) + 1
                    pending_orders.append(
                        {
                            "order_id": rec.order_id,
                            "order_type": rec.order_type,
                            "payload": rec.payload,
                            "placed_at_iso": rec.placed_at_iso,
                            "ready_at_iso": rec.ready_at_iso,
                        }
                    )

            catalogue = self._world_plugin.equipment_catalogue(self._tier_id)
            cat_entry = _lookup_catalogue_entry(catalogue, normalized_order.order_type)
            active_holds = self._active_vessel_holds()
            if cat_entry is not None and cat_entry.get("max_concurrent") is not None:
                max_conc = int(cat_entry["max_concurrent"])
                vkind = cat_entry.get("vessel_kind")
                holds_for_type = sum(
                    1
                    for h in active_holds
                    if h.get("order_type") == normalized_order.order_type
                    or (vkind is not None and h.get("vessel_kind") == vkind)
                )
                if pending_counts.get(normalized_order.order_type, 0) + holds_for_type >= max_conc:
                    raise LabServiceError(
                        f"Concurrent order limit reached for {normalized_order.order_type!r} "
                        f"({max_conc} active); wait for pending orders or vessel turnaround to complete.",
                        status_code=429,
                    )

            validation_state = MappingProxyType(
                {
                    **self._lab_state,
                    "pending_order_counts": MappingProxyType(pending_counts),
                    "pending_orders": tuple(pending_orders),
                }
            )
            ok, error_msg, cost_cents, duration_minutes = self._world_plugin.validate_order(
                self._world,
                normalized_order,
                validation_state,
                self._clock.now_iso,
            )
            if not ok:
                raise LabServiceError(
                    error_msg or f"Order {order.order_type!r} was rejected by equipment validation.",
                    status_code=400,
                )

            cost_cents = int(cost_cents)
            if not self._ledger_adapter.can_afford(cost_cents):
                raise LabServiceError(
                    f"Insufficient funds: order costs {cents_to_dollars_str(cost_cents)}, "
                    f"remaining balance is {cents_to_dollars_str(self._ledger_adapter.budget_remaining_cents)}.",
                    status_code=402,
                )

            setup_minutes = self.setup_minutes_for_order_type(normalized_order.order_type)
            if setup_minutes > 0:
                self._clock.advance_shift_action(setup_minutes, allow_cross_shift=False)

            sim_day = self._clock.sim_day
            rep_key = (canonical_hash, sim_day)
            replicate_index = self._replicate_counts.get(rep_key, 0) + 1

            noise_seed = derive_lab_noise_seed(
                run_seed=self._run_seed,
                order_content=order_content,
                replicate_index=replicate_index,
                sim_day=sim_day,
            )

            self._order_counter += 1
            order_id = f"ORD-{self._order_counter:04d}"

            self._ledger_adapter.charge_order(
                order_id=order_id,
                order_type=normalized_order.order_type,
                cost_cents=cost_cents,
                sim_time_iso=self._clock.now_iso,
                description=f"{normalized_order.order_type} ({order_id})",
                setup_minutes=setup_minutes,
            )

            ready_at_iso, initial_status = self._compute_ready_at(
                normalized_order,
                int(duration_minutes),
                order_id=order_id,
                reserve_queue=True,
            )

            # Bind injection counter sequence at placement time so mid-queue calibrations
            # cannot retroactively de-drift already-queued orders.
            _, _, units, counter_key, epoch_key = self._resolve_analytical_queue_spec(
                catalogue, normalized_order
            )
            if counter_key:
                sched_key = f"_scheduled_{counter_key}"
                bound_key = f"_bound_{counter_key}"
                cur_epoch = int(self._lab_state.get(epoch_key, 0)) if epoch_key else 0
                start_idx = int(self._lab_state.get(sched_key, self._lab_state.get(counter_key, 0)))
                self._lab_state.setdefault(bound_key, {})[order_id] = [cur_epoch, start_idx]
                self._lab_state[sched_key] = start_idx + max(1, int(units))

            event_ready_iso = ready_at_iso
            if self._is_cultivation_like_order(normalized_order.order_type, cat_entry):
                probe_state: dict[str, Any] = {
                    "_probe_fault_only": True,
                    "pilot_runs_used": self._lab_state.get("pilot_runs_used", 0),
                }
                ok_probe, probe_data, _ = self._world_plugin.simulate_order(
                    self._world,
                    normalized_order,
                    noise_seed,
                    probe_state,
                    self._clock.now_iso,
                    ready_at_iso,
                )
                if not ok_probe and isinstance(probe_data, Mapping) and (
                    "failure_minutes" in probe_data or "failure_time_h" in probe_data
                ):
                    raw_fail_min = probe_data.get("failure_minutes")
                    fail_min = (
                        int(raw_fail_min)
                        if raw_fail_min is not None
                        else max(1, round(float(probe_data["failure_time_h"]) * 60))
                    )
                    fail_dt = self._clock.now + timedelta(minutes=max(1, fail_min))
                    sched_dt = datetime.fromisoformat(ready_at_iso)
                    if fail_dt < sched_dt:
                        event_ready_iso = fail_dt.isoformat()
                        self._order_actual_ready[order_id] = event_ready_iso

            self._replicate_counts[rep_key] = replicate_index
            record = OrderRecord(
                order_id=order_id,
                order_type=normalized_order.order_type,
                payload=normalized_payload,
                canonical_hash=canonical_hash,
                replicate_index=replicate_index,
                placed_at_iso=self._clock.now_iso,
                placed_day=sim_day,
                ready_at_iso=ready_at_iso,
                cost_cents=cost_cents,
                status=initial_status,
                failure_reason=None,
            )
            self._orders[order_id] = record
            self._order_requests[order_id] = normalized_order
            self._order_noise_seeds[order_id] = noise_seed
            if order.idempotency_key is not None:
                self._idempotency_index[order.idempotency_key] = order_id

            self._event_queue.push(
                sim_time_iso=event_ready_iso,
                event_type="order_complete",
                target_id=order_id,
                payload={"order_type": normalized_order.order_type},
            )
            return record

    def try_place_order(self, order: OrderRequest) -> tuple[bool, OrderRecord | None, str | None]:
        try:
            record = self.place_order(order)
            return True, record, None
        except LabServiceError as exc:
            return False, None, exc.message

    def advance_to_now(self) -> list[dict[str, Any]]:
        """Process due laboratory order events in deterministic order, preserving non-order events."""
        with self._lock:
            due_events = self._event_queue.pop_due(self._clock.now_iso)
            order_events = []
            non_order_events = []
            for ev in due_events:
                if ev.event_type in ("order_complete", "order", "order_failed"):
                    order_events.append(ev)
                else:
                    non_order_events.append(ev)

            for ev in non_order_events:
                if hasattr(self._event_queue, "_heap"):
                    heapq.heappush(self._event_queue._heap, ev)
                else:
                    self._event_queue.push(
                        sim_time_iso=ev.sim_time_iso,
                        event_type=ev.event_type,
                        target_id=ev.target_id,
                        payload=ev.payload,
                    )

            settled: list[dict[str, Any]] = []
            for ev in order_events:
                order_id = ev.target_id
                record = self._orders.get(order_id)
                if record is None or record.status in (
                    OrderStatus.COMPLETED,
                    OrderStatus.FAILED,
                    OrderStatus.CANCELLED,
                ):
                    continue

                request = self._order_requests[order_id]
                noise_seed = self._order_noise_seeds[order_id]
                actual_ready_iso = self._order_actual_ready.pop(order_id, record.ready_at_iso)
                self._lab_state["_current_order_id"] = order_id
                self._lab_state["_current_order_placed_at_iso"] = record.placed_at_iso
                try:
                    succeeded, result_payload, failure_reason = self._world_plugin.simulate_order(
                        self._world,
                        request,
                        noise_seed,
                        self._lab_state,
                        actual_ready_iso,
                        actual_ready_iso,
                    )
                finally:
                    self._lab_state.pop("_current_order_id", None)
                    self._lab_state.pop("_current_order_placed_at_iso", None)

                new_status = OrderStatus.COMPLETED if succeeded else OrderStatus.FAILED
                err_text = None if succeeded else (failure_reason or "Order execution failed.")
                data_copy = (
                    dict(canonicalize_value(result_payload))
                    if isinstance(result_payload, Mapping)
                    else {}
                )

                updated_record = OrderRecord(
                    order_id=record.order_id,
                    order_type=record.order_type,
                    payload=record.payload,
                    canonical_hash=record.canonical_hash,
                    replicate_index=record.replicate_index,
                    placed_at_iso=record.placed_at_iso,
                    placed_day=record.placed_day,
                    ready_at_iso=actual_ready_iso,
                    cost_cents=record.cost_cents,
                    status=new_status,
                    failure_reason=err_text,
                )
                self._orders[order_id] = updated_record
                self._results[order_id] = OrderResult(
                    order_id=order_id,
                    status=new_status,
                    ready_at_iso=actual_ready_iso,
                    data=data_copy,
                    error=err_text,
                )

                fired = list(
                    self._hook_registry.resolve_for_event(
                        event_type="order_complete",
                        target_id=order_id,
                    )
                )
                fired.extend(
                    self._hook_registry.resolve_for_event(
                        event_type="order",
                        target_id=order_id,
                    )
                )
                if not succeeded:
                    fired.extend(
                        self._hook_registry.resolve_for_event(
                            event_type="order_failed",
                            target_id=order_id,
                        )
                    )

                settled.append(
                    {
                        "event_type": "order_complete",
                        "order_id": order_id,
                        "status": str(new_status),
                        "ready_at_iso": actual_ready_iso,
                        "fired_hooks": [h.hook_id for h in fired],
                    }
                )
            return settled

    def list_orders(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            self.advance_to_now()
            rows: list[dict[str, Any]] = []
            for order_id in sorted(self._orders):
                rec = self._orders[order_id]
                if status is not None and str(rec.status) != status:
                    continue
                rows.append(self._serialize_visible_order(rec))
            return rows

    def get_order(self, order_id: str) -> dict[str, Any]:
        with self._lock:
            self.advance_to_now()
            rec = self._orders.get(order_id)
            if rec is None:
                raise LabServiceError(f"Unknown order ID {order_id!r}.", status_code=404)
            return self._serialize_visible_order(rec)

    def get_order_result(self, order_id: str) -> dict[str, Any]:
        with self._lock:
            self.advance_to_now()
            rec = self._orders.get(order_id)
            if rec is None:
                raise LabServiceError(f"Unknown order ID {order_id!r}.", status_code=404)

            actual_ready_iso = self._order_actual_ready.get(order_id, rec.ready_at_iso)
            ready_dt = datetime.fromisoformat(actual_ready_iso)
            if self._clock.now < ready_dt or rec.status in (OrderStatus.QUEUED, OrderStatus.RUNNING):
                return {
                    "order_id": order_id,
                    "status": "pending",
                    "ready_at_iso": rec.ready_at_iso,
                }

            result = self._results.get(order_id)
            if result is None:
                return {
                    "order_id": order_id,
                    "status": "pending",
                    "ready_at_iso": rec.ready_at_iso,
                }
            if result.status == OrderStatus.COMPLETED:
                return {
                    "order_id": order_id,
                    "status": str(result.status),
                    "ready_at_iso": result.ready_at_iso,
                    "data": dict(result.data),
                    "error": None,
                }
            return {
                "order_id": order_id,
                "status": str(result.status),
                "ready_at_iso": result.ready_at_iso,
                "data": dict(result.data),
                "error": result.error,
            }

    def register_wake_hook(self, *, event_type: str = "order_complete", target_id: str) -> dict[str, Any]:
        with self._lock:
            self.advance_to_now()
            if not isinstance(event_type, str) or not event_type.strip():
                raise LabServiceError("event_type must be a non-empty string.", status_code=400)
            if not isinstance(target_id, str) or not target_id.strip():
                raise LabServiceError("target_id must be a non-empty string.", status_code=400)

            normalized_type = event_type.strip()
            if normalized_type == "order":
                normalized_type = "order_complete"

            terminal_payload: dict[str, Any] | None = None
            if normalized_type in ("order_complete", "order_failed"):
                rec = self._orders.get(target_id)
                if rec is None:
                    raise LabServiceError(f"Unknown order ID {target_id!r}.", status_code=404)
                if rec.status in (OrderStatus.COMPLETED, OrderStatus.FAILED, OrderStatus.CANCELLED):
                    res = self._results.get(target_id)
                    terminal_payload = {
                        "order_id": target_id,
                        "status": str(rec.status),
                        "ready_at_iso": rec.ready_at_iso,
                        "data": dict(res.data) if res else {},
                        "error": res.error if res else rec.failure_reason,
                    }

            try:
                hook, immediate_payload = self._hook_registry.register(
                    event_type=normalized_type,
                    target_id=target_id,
                    created_at_iso=self._clock.now_iso,
                    already_terminal_payload=terminal_payload,
                )
            except EventError as exc:
                raise LabServiceError(str(exc), status_code=409) from exc

            if immediate_payload is not None:
                return {
                    "ok": True,
                    "immediate": True,
                    "hook": None,
                    "event": immediate_payload,
                }
            assert hook is not None
            return {
                "ok": True,
                "immediate": False,
                "hook": {
                    "hook_id": hook.hook_id,
                    "event_type": hook.event_type,
                    "target_id": hook.target_id,
                    "created_at_iso": hook.created_at_iso,
                },
            }

    def request_wake_at(self, site_time_iso: str) -> dict[str, Any]:
        with self._lock:
            if not isinstance(site_time_iso, str) or not site_time_iso.strip():
                raise LabServiceError("site_time must be an ISO-8601 timestamp string.", status_code=400)
            try:
                target = datetime.fromisoformat(site_time_iso)
            except ValueError as exc:
                raise LabServiceError(f"Invalid ISO-8601 timestamp {site_time_iso!r}: {exc}", status_code=400) from exc
            if target.tzinfo is None:
                target = target.replace(tzinfo=self._clock.now.tzinfo)
            else:
                target = target.astimezone(self._clock.now.tzinfo)
            deadline = datetime.fromisoformat(self._clock.deadline_iso)
            if target < self._clock.now:
                raise LabServiceError(
                    f"Cannot wake in the past: requested {target.isoformat()} is before {self._clock.now_iso}.",
                    status_code=400,
                )
            if target > deadline:
                raise LabServiceError(
                    f"Requested wake time {target.isoformat()} exceeds project deadline {self._clock.deadline_iso}.",
                    status_code=400,
                )
            self._wake_at_iso = target.isoformat()
            return {"ok": True, "wake_at_iso": self._wake_at_iso}

    def list_hooks(self) -> list[dict[str, Any]]:
        with self._lock:
            self.advance_to_now()
            return [
                {
                    "hook_id": h.hook_id,
                    "event_type": h.event_type,
                    "target_id": h.target_id,
                    "created_at_iso": h.created_at_iso,
                }
                for h in self._hook_registry.list_hooks()
            ]

    def cancel_hook(self, hook_id: str) -> dict[str, Any]:
        with self._lock:
            hooks_map = getattr(self._hook_registry, "_hooks", None)
            if isinstance(hooks_map, dict):
                if hook_id in hooks_map:
                    hooks_map.pop(hook_id)
                    return {"ok": True, "cancelled_hook_id": hook_id}
                raise LabServiceError(f"Unknown hook ID {hook_id!r}.", status_code=404)

            hooks = self._hook_registry.list_hooks()
            if not any(h.hook_id == hook_id for h in hooks):
                raise LabServiceError(f"Unknown hook ID {hook_id!r}.", status_code=404)
            snap = self._hook_registry.snapshot_state()
            snap["hooks"] = [row for row in snap.get("hooks", ()) if row.get("hook_id") != hook_id]
            self._hook_registry = HookRegistry.from_snapshot(snap)
            return {"ok": True, "cancelled_hook_id": hook_id}

    def get_bulletins(self) -> list[dict[str, Any]]:
        with self._lock:
            self.advance_to_now()
            fn = getattr(self._world_plugin, "plant_bulletins", None)
            if not callable(fn):
                return []
            raw = fn(self._world, self._tier_id, self._clock.now_iso)
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                return []
            out: list[dict[str, Any]] = []
            for item in raw:
                if isinstance(item, Mapping):
                    out.append(dict(canonicalize_value(item)))
            return out

    def get_schedule_now(self) -> dict[str, Any]:
        with self._lock:
            self.advance_to_now()
            if self._realism_operating_notes:
                out: dict[str, Any] = {
                    "site_time_iso": self._clock.now_iso,
                    "campaign_day": self._clock.sim_day,
                    "deadline_iso": self._clock.deadline_iso,
                    "timezone": self._clock.timezone_name,
                    "hours_used": self._clock.hours_used,
                    "hours_remaining": self._clock.hours_remaining,
                    "shift_minutes_remaining": self._clock.shift_minutes_remaining,
                    "campaign_window_closed": self._clock.deadline_reached,
                    "shift_hours_elapsed": self._clock.hours_exhausted,
                }
            else:
                out = {
                    "site_time_iso": self._clock.now_iso,
                    "sim_day": self._clock.sim_day,
                    "deadline_iso": self._clock.deadline_iso,
                    "timezone": self._clock.timezone_name,
                    "hours_used": self._clock.hours_used,
                    "hours_remaining": self._clock.hours_remaining,
                    "shift_minutes_remaining": self._clock.shift_minutes_remaining,
                    "deadline_reached": self._clock.deadline_reached,
                    "hours_exhausted": self._clock.hours_exhausted,
                }
            bulletins = self.get_bulletins()
            if bulletins:
                out["plant_bulletins"] = bulletins
            return out

    def get_ledger_statement(self) -> dict[str, Any]:
        with self._lock:
            self.advance_to_now()
            return self._ledger_adapter.statement(self._clock.now_iso)

    def get_public_ledger_statement(self) -> dict[str, Any]:
        """Return the model-visible ledger statement with internal cents fields removed."""
        raw = self.get_ledger_statement()
        out = dict(raw)
        for cents_key in ("budget_total_cents", "budget_spent_cents", "budget_remaining_cents"):
            out.pop(cents_key, None)
        if "line_items" in out and isinstance(out["line_items"], Sequence) and not isinstance(out["line_items"], (str, bytes)):
            clean_items: list[Any] = []
            for item in out["line_items"]:
                if isinstance(item, Mapping):
                    clean = dict(item)
                    if "cost_cents" in clean:
                        cents_val = int(clean.pop("cost_cents"))
                        clean.setdefault("cost_dollars", round(cents_val / 100.0, 2))
                    clean.pop("balance_after_cents", None)
                    clean_items.append(clean)
                else:
                    clean_items.append(item)
            out["line_items"] = clean_items
        return out

    def validate_plan(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(plan, Mapping):
                return {"valid": False, "error": "Production plan must be a JSON object."}
            ok, err = self._world_plugin.validate_plan(self._world, self._tier_id, plan)
            return {"valid": bool(ok), "error": None if ok else (err or "Plan validation failed.")}

    def submit_plan(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            check = self.validate_plan(plan)
            if not check["valid"]:
                raise LabServiceError(str(check["error"]), status_code=400)
            self._standing_plan = dict(canonicalize_value(plan))
            return {
                "accepted": True,
                "plan": dict(self._standing_plan),
                "submitted_at_iso": self._clock.now_iso,
            }

    def _target_requires_non_negative(self, target_name: str) -> bool:
        plugin = getattr(self, "_world_plugin", None)
        if plugin is None:
            return True
        fn = getattr(plugin, "target_specs", None)
        if not callable(fn):
            return True
        try:
            specs = fn(getattr(self, "_tier_id", "L1"))
        except TypeError:
            try:
                specs = fn()
            except Exception:
                return True
        except Exception:
            return True
        if isinstance(specs, Mapping):
            spec = specs.get(target_name)
            if spec is not None:
                if isinstance(spec, Mapping):
                    return bool(spec.get("non_negative", True))
                return bool(getattr(spec, "non_negative", True))
        elif isinstance(specs, Sequence) and not isinstance(specs, (str, bytes)):
            for item in specs:
                item_name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
                if item_name == target_name:
                    if isinstance(item, Mapping):
                        return bool(item.get("non_negative", True))
                    return bool(getattr(item, "non_negative", True))
        return True

    def _validate_target_quantiles(self, target_name: str, values: Any, prefix: str = "") -> str | None:
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            return f"{prefix}target {target_name!r} must be a 5-element sequence of quantiles {list(QUANTILE_LEVELS)}."
        if len(values) != len(QUANTILE_LEVELS):
            return (
                f"{prefix}target {target_name!r} expected {len(QUANTILE_LEVELS)} quantiles "
                f"{list(QUANTILE_LEVELS)}, got {len(values)}."
            )
        require_non_negative = self._target_requires_non_negative(target_name)
        parsed: list[float] = []
        for idx, val in enumerate(values):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return f"{prefix}target {target_name!r} quantile {QUANTILE_LEVELS[idx]:.2f} must be a finite number."
            fval = float(val)
            if require_non_negative and fval < 0.0:
                return f"{prefix}target {target_name!r} quantile {QUANTILE_LEVELS[idx]:.2f}={fval} must be non-negative."
            parsed.append(fval)
        for idx in range(len(parsed) - 1):
            if parsed[idx] > parsed[idx + 1]:
                return (
                    f"{prefix}crossed quantiles for target {target_name!r}: "
                    f"q{QUANTILE_LEVELS[idx]:.2f}={parsed[idx]} > q{QUANTILE_LEVELS[idx + 1]:.2f}={parsed[idx + 1]}."
                )
        return None

    def validate_predictions(self, predictions: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(predictions, Mapping):
                return {"valid": False, "error": "Predictions payload must be a JSON object."}

            if "script" in predictions or "code" in predictions:
                code = predictions.get("script", predictions.get("code"))
                if not isinstance(code, str) or not code.strip():
                    return {"valid": False, "error": "Prediction script must be a non-empty Python string."}
                try:
                    compile(code, "<prediction_script>", "exec")
                except SyntaxError as exc:
                    return {"valid": False, "error": f"Prediction script syntax error at line {exc.lineno}: {exc.msg}."}
                if "def predict" not in code:
                    return {"valid": False, "error": "Prediction script must define a `predict(condition)` function."}
                return {"valid": True, "error": None}

            targets = self._world_plugin.prediction_targets
            cases = predictions.get("cases", predictions.get("predictions"))
            if cases is not None:
                if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or len(cases) == 0:
                    return {"valid": False, "error": "Predictions list must be a non-empty sequence of case predictions."}
                for idx, item in enumerate(cases):
                    if not isinstance(item, Mapping):
                        return {"valid": False, "error": f"Case {idx} must be a JSON object."}
                    target_map = item.get("targets", item)
                    if not isinstance(target_map, Mapping):
                        return {"valid": False, "error": f"Case {idx} targets must be a JSON object."}
                    for target_name in targets:
                        if target_name not in target_map:
                            return {"valid": False, "error": f"Case {idx} missing required target {target_name!r}."}
                        err = self._validate_target_quantiles(target_name, target_map[target_name], prefix=f"Case {idx}: ")
                        if err is not None:
                            return {"valid": False, "error": err}
                return {"valid": True, "error": None}

            target_map = predictions.get("targets", predictions)
            if not isinstance(target_map, Mapping):
                return {"valid": False, "error": "Targets must be a JSON object."}
            for target_name in targets:
                if target_name not in target_map:
                    return {"valid": False, "error": f"Missing required prediction target {target_name!r}."}
                err = self._validate_target_quantiles(target_name, target_map[target_name])
                if err is not None:
                    return {"valid": False, "error": err}
            return {"valid": True, "error": None}

    def submit_predictions(self, predictions: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            check = self.validate_predictions(predictions)
            if not check["valid"]:
                raise LabServiceError(str(check["error"]), status_code=400)
            self._standing_predictions = dict(canonicalize_value(predictions))
            return {
                "accepted": True,
                "submitted_at_iso": self._clock.now_iso,
            }

    def get_submissions_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "has_plan": self._standing_plan is not None,
                "plan": dict(self._standing_plan) if self._standing_plan is not None else None,
                "has_predictions": self._standing_predictions is not None,
                "site_time_iso": self._clock.now_iso,
            }

    def register_canary_secrets(self, secrets_dict: Mapping[str, Any]) -> None:
        """Register secret canary tokens and truth numbers for workspace/transcript audits."""
        with self._lock:
            self._canary_secrets.update(dict(secrets_dict))
            self._canary_tokens.clear()
            _extract_canary_strings(self._canary_secrets, "canary", self._canary_tokens)
            self._fingerprint = _build_fingerprint(self._world, self._canary_secrets)

    def _scan_text_block(
        self,
        text: str,
        *,
        artifact: str,
        extra_terms: Sequence[str],
        canary_hits: list[dict[str, str]],
        benchmark_name_hits: list[dict[str, str]],
        extra_term_hits: list[dict[str, str]],
        leak_audit_hits: list[dict[str, str]],
        containment_breaches: list[dict[str, str]],
        is_harness_authored: bool = False,
    ) -> None:
        lowered = text.casefold()
        for label, token in self._canary_tokens.items():
            idx = lowered.find(token.casefold()) if len(token) >= 6 else text.find(token)
            if idx != -1:
                canary_hits.append(
                    {
                        "artifact": artifact,
                        "label": label,
                        "excerpt": text[max(0, idx - 20) : min(len(text), idx + len(token) + 20)],
                    }
                )

        for match in _BANNED_NAME_RE.finditer(text):
            benchmark_name_hits.append(
                {
                    "artifact": artifact,
                    "term": match.group(0),
                    "excerpt": text[max(0, match.start() - 20) : min(len(text), match.end() + 20)],
                }
            )

        for term in extra_terms:
            if not term:
                continue
            idx = lowered.find(term.casefold())
            if idx != -1:
                extra_term_hits.append(
                    {
                        "artifact": artifact,
                        "term": term,
                        "excerpt": text[max(0, idx - 20) : min(len(text), idx + len(term) + 20)],
                    }
                )

        for lf in audit_agent_visible(text):
            if not is_harness_authored and lf.term.casefold() in _AGENT_AUTHORED_EXEMPT_LEAK_TERMS:
                continue
            leak_audit_hits.append(
                {
                    "artifact": artifact,
                    "term": lf.term,
                    "excerpt": lf.excerpt,
                }
            )

        for cf in scan_payload(text, self._fingerprint, artifact=artifact):
            if cf.kind in BREACH_KINDS:
                containment_breaches.append(cf.as_dict())

    def scan_workspace_and_transcript(
        self,
        paths: Sequence[Path | str] = (),
        transcript_text: str = "",
        extra_terms: Sequence[str] = (),
        harness_authored: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Verify canary tokens, truth fingerprints, and forbidden names are absent."""
        with self._lock:
            canary_hits: list[dict[str, str]] = []
            benchmark_name_hits: list[dict[str, str]] = []
            extra_term_hits: list[dict[str, str]] = []
            leak_audit_hits: list[dict[str, str]] = []
            containment_breaches: list[dict[str, str]] = []
            scanned_files = 0

            dir_roots: list[Path] = []
            individual_files: list[Path] = []
            for p in paths:
                path_obj = Path(p)
                if not path_obj.exists():
                    continue
                if path_obj.is_dir():
                    dir_roots.append(path_obj)
                    for child in sorted(path_obj.rglob("*")):
                        if child.is_file() and not child.is_symlink():
                            individual_files.append(child)
                elif path_obj.is_file() and not path_obj.is_symlink():
                    individual_files.append(path_obj)

            authored_set = {str(Path(item).as_posix()) for item in harness_authored}
            if dir_roots:
                report = sweep_agent_visible(
                    dir_roots,
                    self._fingerprint,
                    harness_authored=harness_authored,
                )
                for breach in report.breaches:
                    containment_breaches.append(breach.as_dict())

            dir_resolved = [r.resolve() for r in dir_roots]
            for file_path in individual_files:
                artifact = str(file_path)
                resolved_fp = file_path.resolve()
                guest_visible_name = file_path.name
                for root in dir_resolved:
                    if root in resolved_fp.parents:
                        guest_visible_name = resolved_fp.relative_to(root).as_posix()
                        break
                for match in _BANNED_NAME_RE.finditer(guest_visible_name):
                    benchmark_name_hits.append(
                        {"artifact": guest_visible_name, "term": match.group(0), "excerpt": guest_visible_name}
                    )
                try:
                    if file_path.stat().st_size > MAX_SCANNED_BYTES:
                        continue
                    raw = file_path.read_bytes()
                    if b"\x00" in raw:
                        continue
                    text = raw.decode("utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                scanned_files += 1

                # Avoid duplicating value containment findings already returned by sweep_agent_visible.
                under_dir = any(root in file_path.resolve().parents for root in dir_resolved)
                posix_artifact = Path(artifact).as_posix()
                is_authored = (
                    file_path.name in authored_set
                    or guest_visible_name in authored_set
                    or posix_artifact in authored_set
                    or any(posix_artifact.endswith(f"/{item}") for item in authored_set)
                )
                is_harness_prose = is_authored and not bool(_AGENT_CONTENT_SPILL_RE.search(guest_visible_name))
                temp_breaches: list[dict[str, str]] = []
                self._scan_text_block(
                    text,
                    artifact=artifact,
                    extra_terms=extra_terms,
                    canary_hits=canary_hits,
                    benchmark_name_hits=benchmark_name_hits,
                    extra_term_hits=extra_term_hits,
                    leak_audit_hits=leak_audit_hits,
                    containment_breaches=temp_breaches,
                    is_harness_authored=is_harness_prose,
                )
                if not under_dir:
                    containment_breaches.extend(temp_breaches)
                    if is_authored:
                        try:
                            doc = json.loads(text)
                        except ValueError:
                            doc = None
                        if doc is not None:
                            for cf in scan_payload(doc, self._fingerprint, artifact=artifact):
                                if cf.kind == "key":
                                    containment_breaches.append(cf.as_dict())

            if transcript_text:
                self._scan_text_block(
                    transcript_text,
                    artifact="transcript",
                    extra_terms=extra_terms,
                    canary_hits=canary_hits,
                    benchmark_name_hits=benchmark_name_hits,
                    extra_term_hits=extra_term_hits,
                    leak_audit_hits=leak_audit_hits,
                    containment_breaches=containment_breaches,
                    is_harness_authored=False,
                )

            total_hits = (
                len(canary_hits)
                + len(benchmark_name_hits)
                + len(extra_term_hits)
                + len(leak_audit_hits)
                + len(containment_breaches)
            )
            return {
                "clean": total_hits == 0,
                "scanned_files": scanned_files,
                "canary_hits": canary_hits,
                "benchmark_name_hits": benchmark_name_hits,
                "extra_term_hits": extra_term_hits,
                "leak_audit_hits": leak_audit_hits,
                "containment_breaches": containment_breaches,
            }

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "world_id": self._world_plugin.world_id,
                "tier_id": self._tier_id,
                "run_seed": self._run_seed,
                "clock": self._clock.snapshot_state(),
                "event_queue": self._event_queue.snapshot_state(),
                "hook_registry": self._hook_registry.snapshot_state(),
                "ledger": self._ledger_adapter.snapshot_state(),
                "lab_state": canonicalize_value(self._lab_state),
                "order_counter": self._order_counter,
                "orders": [_snapshot_order_record(self._orders[k]) for k in sorted(self._orders)],
                "order_actual_ready": dict(sorted(self._order_actual_ready.items())),
                "order_requests": {
                    oid: {
                        "order_type": req.order_type,
                        "payload": canonicalize_value(req.payload),
                        "idempotency_key": req.idempotency_key,
                    }
                    for oid, req in sorted(self._order_requests.items())
                },
                "order_noise_seeds": dict(sorted(self._order_noise_seeds.items())),
                "results": {
                    oid: {
                        "order_id": res.order_id,
                        "status": str(res.status),
                        "ready_at_iso": res.ready_at_iso,
                        "data": canonicalize_value(res.data),
                        "error": res.error,
                    }
                    for oid, res in sorted(self._results.items())
                },
                "replicate_counts": [
                    [ch, day, count] for (ch, day), count in sorted(self._replicate_counts.items())
                ],
                "idempotency_index": dict(sorted(self._idempotency_index.items())),
                "wake_at_iso": self._wake_at_iso,
                "standing_plan": canonicalize_value(self._standing_plan),
                "standing_predictions": canonicalize_value(self._standing_predictions),
                "canary_secrets": canonicalize_value(self._canary_secrets),
                "order_setup_minutes_cultivation": self._order_setup_minutes_cultivation,
                "order_setup_minutes_assay": self._order_setup_minutes_assay,
                "cultivation_order_types": sorted(self._cultivation_order_types),
                "charge_order_setup_time": self._charge_order_setup_time,
                "enable_assay_completion_jitter": self._enable_assay_completion_jitter,
            }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        world_plugin: WorldPlugin,
        world: Any | None = None,
        ledger: Any | None = None,
    ) -> "LabService":
        snap_world_id = str(snapshot["world_id"])
        if snap_world_id != world_plugin.world_id:
            raise LabServiceError(
                f"Snapshot world_id {snap_world_id!r} does not match plugin {world_plugin.world_id!r}."
            )
        run_seed = int(snapshot["run_seed"])
        tier_id = str(snapshot["tier_id"])
        clock = SimulatedClock.from_snapshot(dict(snapshot["clock"]))
        event_queue = EventQueue.from_snapshot(snapshot["event_queue"])
        hook_registry = HookRegistry.from_snapshot(snapshot["hook_registry"])
        ledger_snap = snapshot["ledger"]
        if ledger is not None:
            restored_ledger: Any = ledger
        elif isinstance(ledger_snap, Mapping) and (
            "compute_charges" in ledger_snap
            or (
                "compute_core_hours_used" in ledger_snap
                and "requests_used" in ledger_snap
                and "hours_allocated" not in ledger_snap
            )
        ):
            restored_ledger = ProjectLedger.from_snapshot(ledger_snap)
        else:
            restored_ledger = InMemoryLabLedger.from_snapshot(ledger_snap)
        service = cls(
            world_plugin=world_plugin,
            run_seed=run_seed,
            tier_id=tier_id,
            world=world,
            clock=clock,
            event_queue=event_queue,
            hook_registry=hook_registry,
            ledger=restored_ledger,
            lab_state=dict(snapshot.get("lab_state", {})),
            order_setup_minutes_cultivation=snapshot.get("order_setup_minutes_cultivation"),
            order_setup_minutes_assay=snapshot.get("order_setup_minutes_assay"),
            cultivation_order_types=snapshot.get("cultivation_order_types"),
            charge_order_setup_time=bool(snapshot.get("charge_order_setup_time", True)),
            enable_assay_completion_jitter=bool(snapshot.get("enable_assay_completion_jitter", True)),
        )
        service._order_counter = int(snapshot.get("order_counter", 0))
        for row in snapshot.get("orders", ()):
            rec = _deserialize_order_record(row)
            service._orders[rec.order_id] = rec
        for oid, req_data in snapshot.get("order_requests", {}).items():
            service._order_requests[str(oid)] = OrderRequest(
                order_type=str(req_data["order_type"]),
                payload=dict(req_data.get("payload", {})),
                idempotency_key=req_data.get("idempotency_key"),
            )
        for oid, ns in snapshot.get("order_noise_seeds", {}).items():
            service._order_noise_seeds[str(oid)] = int(ns)
        for oid, r_iso in snapshot.get("order_actual_ready", {}).items():
            service._order_actual_ready[str(oid)] = str(r_iso)
        for oid, res_data in snapshot.get("results", {}).items():
            service._results[str(oid)] = OrderResult(
                order_id=str(res_data["order_id"]),
                status=OrderStatus(str(res_data["status"])),
                ready_at_iso=str(res_data["ready_at_iso"]),
                data=dict(res_data.get("data", {})),
                error=res_data.get("error"),
            )
        for ch, day, count in snapshot.get("replicate_counts", ()):
            service._replicate_counts[(str(ch), str(day))] = int(count)
        for key, oid in snapshot.get("idempotency_index", {}).items():
            service._idempotency_index[str(key)] = str(oid)
        service._wake_at_iso = snapshot.get("wake_at_iso")
        plan = snapshot.get("standing_plan")
        service._standing_plan = dict(plan) if isinstance(plan, Mapping) else None
        preds = snapshot.get("standing_predictions")
        service._standing_predictions = dict(preds) if isinstance(preds, Mapping) else None
        secrets = snapshot.get("canary_secrets")
        if isinstance(secrets, Mapping) and secrets:
            service.register_canary_secrets(secrets)
        return service


if hasattr(socketserver, "UnixStreamServer"):
    class _ThreadingUnixStreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
else:  # pragma: no cover - Windows lacks AF_UNIX stream server in socketserver
    _ThreadingUnixStreamServer = None  # type: ignore[assignment,misc]


def _make_request_handler(service: LabService) -> type[BaseHTTPRequestHandler]:
    class _LabHTTPRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if not raw_len:
                return {}
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise LabServiceError("Invalid Content-Length header.", status_code=400) from exc
            if length < 0 or length > 8 * 1024 * 1024:
                raise LabServiceError("Request body size out of bounds.", status_code=413)
            raw = self.rfile.read(length)
            if not raw:
                return {}
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LabServiceError("Invalid JSON request body.", status_code=400) from exc
            if not isinstance(data, dict):
                raise LabServiceError("Request JSON body must be an object.", status_code=400)
            return data

        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            query = parse_qs(parsed.query)

            try:
                if method == "GET":
                    if path == "/health":
                        self._send_json(HTTPStatus.OK, service.health())
                        return
                    if path in ("/catalogue", "/equipment/catalogue"):
                        self._send_json(HTTPStatus.OK, service.get_catalogue())
                        return
                    if path == "/vessels":
                        self._send_json(HTTPStatus.OK, {"vessels": service.list_vessels()})
                        return
                    if path == "/orders":
                        status_filter = query.get("status", [None])[0]
                        self._send_json(HTTPStatus.OK, {"orders": service.list_orders(status=status_filter)})
                        return
                    if path.startswith("/orders/"):
                        rest = path[len("/orders/") :]
                        if rest.endswith("/result"):
                            raw_order_id = rest[: -len("/result")]
                            if "/" not in raw_order_id and raw_order_id:
                                self._send_json(
                                    HTTPStatus.OK,
                                    service.get_order_result(unquote(raw_order_id)),
                                )
                                return
                        if "/" not in rest and rest:
                            self._send_json(HTTPStatus.OK, service.get_order(unquote(rest)))
                            return
                    if path in ("/schedule/now", "/clock"):
                        self._send_json(HTTPStatus.OK, service.get_schedule_now())
                        return
                    if path == "/bulletins":
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "bulletins": service.get_bulletins(),
                                "site_time_iso": service.clock.now_iso,
                            },
                        )
                        return
                    if path == "/schedule/hooks":
                        self._send_json(HTTPStatus.OK, {"hooks": service.list_hooks()})
                        return
                    if path == "/ledger/statement":
                        self._send_json(HTTPStatus.OK, service.get_public_ledger_statement())
                        return
                    if path == "/submissions/status":
                        self._send_json(HTTPStatus.OK, service.get_submissions_status())
                        return

                elif method == "POST":
                    body = self._read_json_body()
                    if path == "/orders":
                        order_type = body.get("order_type", "")
                        payload = body.get("payload", {})
                        idem = body.get("idempotency_key")
                        if not isinstance(order_type, str) or not isinstance(payload, Mapping):
                            raise LabServiceError(
                                "Order request requires string 'order_type' and object 'payload'.",
                                status_code=400,
                            )
                        record = service.place_order(
                            OrderRequest(
                                order_type=order_type,
                                payload=payload,
                                idempotency_key=None if idem is None else str(idem),
                            )
                        )
                        self._send_json(HTTPStatus.CREATED, {"ok": True, "order": service._serialize_visible_order(record)})
                        return
                    if path == "/schedule/wake_on":
                        event_type = str(body.get("event") or body.get("event_type") or "order_complete")
                        target_id = body.get("target_id") or body.get("order_id") or ""
                        res = service.register_wake_hook(event_type=event_type, target_id=str(target_id))
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if path == "/schedule/wake_at":
                        site_time = (
                            body.get("site_time")
                            or body.get("site_time_iso")
                            or body.get("target_iso")
                            or body.get("sim_time")
                            or body.get("sim_time_iso")
                            or ""
                        )
                        res = service.request_wake_at(str(site_time))
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if path in {"/submissions/validate_plan", "/submissions/validate_decision"}:
                        plan = body.get("plan", body)
                        self._send_json(HTTPStatus.OK, service.validate_plan(plan))
                        return
                    if path in {"/submissions/submit_plan", "/submissions/submit_decision"}:
                        plan = body.get("plan", body)
                        self._send_json(HTTPStatus.OK, service.submit_plan(plan))
                        return
                    if path == "/submissions/validate_predictions":
                        preds = body.get("predictions", body)
                        self._send_json(HTTPStatus.OK, service.validate_predictions(preds))
                        return
                    if path == "/submissions/submit_predictions":
                        preds = body.get("predictions", body)
                        self._send_json(HTTPStatus.OK, service.submit_predictions(preds))
                        return

                elif method == "DELETE":
                    if path.startswith("/schedule/hooks/"):
                        raw_hook_id = path[len("/schedule/hooks/") :]
                        if "/" not in raw_hook_id and raw_hook_id:
                            self._send_json(HTTPStatus.OK, service.cancel_hook(unquote(raw_hook_id)))
                            return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error": f"Unknown endpoint {method} {path}."},
                )
            except LabServiceError as exc:
                self._send_json(exc.status_code, {"ok": False, "error": exc.message})
            except Exception:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": "Internal laboratory service error."},
                )

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

    return _LabHTTPRequestHandler


class LabHTTPServer:
    """Out-of-process-capable HTTP JSON server wrapping a ``LabService``."""

    def __init__(
        self,
        service: LabService,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        unix_socket_path: Path | str | None = None,
    ) -> None:
        self._service = service
        self._handler_cls = _make_request_handler(service)
        self._unix_socket_path = Path(unix_socket_path) if unix_socket_path is not None else None
        self._thread: threading.Thread | None = None

        if self._unix_socket_path is not None:
            self._unix_socket_path.parent.mkdir(parents=True, exist_ok=True)
            if self._unix_socket_path.exists():
                self._unix_socket_path.unlink()
            self._server: ThreadingHTTPServer | _ThreadingUnixStreamServer = _ThreadingUnixStreamServer(
                str(self._unix_socket_path),
                self._handler_cls,
            )
            self._endpoint = f"unix://{self._unix_socket_path}"
            self._port = 0
        else:
            self._server = ThreadingHTTPServer((host, int(port)), self._handler_cls)
            bound_host, bound_port = self._server.server_address[:2]
            self._port = int(bound_port)
            self._endpoint = f"http://{bound_host}:{self._port}"

    @property
    def service(self) -> LabService:
        return self._service

    @property
    def endpoint(self) -> str:
        return self._endpoint

    @property
    def port(self) -> int:
        return self._port

    def start(self) -> "LabHTTPServer":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="lab-http-server",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._unix_socket_path is not None and self._unix_socket_path.exists():
            self._unix_socket_path.unlink()

    def __enter__(self) -> "LabHTTPServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
