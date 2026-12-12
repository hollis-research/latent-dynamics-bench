"""In-world project resource ledger (lab dollars, hours, compute, and request backstop).

This module tracks strictly **in-world project resources** for an experimental
campaign:
- Lab money budget in exact integer cents (``to_cents`` / ``cents_to_dollars_str``),
  charged upfront when an order starts and never refunded on failed, aborted, or
  unfinished runs.
- Agent working hours allocation via ``SimulatedClock``.
- Background compute core-hours allocation.
- The 2x model request allowance safety backstop.

API / inference USD spend is **completely separate** from in-world lab dollars:
our own API/inference USD spend stays in ``organon.labos.phase_spend`` and
``organon.labos.spend_review`` (``o010-shiftwork``, pause-only $15/run,
$100/phase) and is NEVER mixed with in-world lab dollars tracked here.
"""

from __future__ import annotations

import copy
from datetime import datetime
from decimal import Decimal
import math
from typing import Any, Mapping

from .clock import SimulatedClock
from .types import LedgerSnapshot, cents_to_dollars_str, to_cents


_COMPUTE_EPSILON = 1e-12


class LedgerError(ValueError):
    """Base error for rejected project resource charges or invalid ledger inputs."""


class InsufficientFundsError(LedgerError):
    """Raised when an order cost exceeds the remaining in-world lab dollar balance."""

    def __init__(
        self,
        *,
        order_id: str,
        requested_cents: int,
        remaining_cents: int,
    ) -> None:
        self.order_id = order_id
        self.requested_cents = requested_cents
        self.remaining_cents = remaining_cents
        super().__init__(
            f"order {order_id!r} rejected: requested {cents_to_dollars_str(requested_cents)} "
            f"exceeds remaining balance {cents_to_dollars_str(remaining_cents)}"
        )


class ComputeBudgetError(LedgerError):
    """Raised when a background job exceeds the remaining compute core-hour allocation."""

    def __init__(
        self,
        *,
        job_id: str,
        requested_core_hours: float,
        remaining_core_hours: float,
    ) -> None:
        self.job_id = job_id
        self.requested_core_hours = requested_core_hours
        self.remaining_core_hours = remaining_core_hours
        super().__init__(
            f"compute job {job_id!r} rejected: requested {requested_core_hours:.4f} core-hours "
            f"exceeds remaining compute allocation {remaining_core_hours:.4f} core-hours"
        )


def _require_non_bool_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    return value


def _require_finite_non_negative_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative")
    return fval


def _validate_iso_timestamp(value: str, *, field_name: str = "sim_time_iso") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp string")
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid {field_name}: {value!r}") from exc
    return value


class ProjectLedger:
    """Authoritative tracker for in-world money, compute core-hours, and request backstop."""

    def __init__(
        self,
        budget_total_cents: int | None = None,
        *,
        budget_dollars: int | float | str | Decimal | None = None,
        compute_core_hours_allocated: float = 0.0,
        request_allowance: int = 0,
        clock: SimulatedClock | None = None,
    ) -> None:
        if budget_total_cents is not None and budget_dollars is not None:
            raise ValueError("specify either budget_total_cents or budget_dollars, not both")
        if budget_total_cents is None and budget_dollars is None:
            raise ValueError("budget_total_cents or budget_dollars is required")

        if budget_total_cents is not None:
            total_cents = _require_non_bool_int(
                budget_total_cents, field_name="budget_total_cents"
            )
        else:
            assert budget_dollars is not None
            total_cents = to_cents(budget_dollars)

        if total_cents < 0:
            raise ValueError("budget_total_cents must be non-negative")

        allocated_core_hours = _require_finite_non_negative_float(
            compute_core_hours_allocated, field_name="compute_core_hours_allocated"
        )
        allowance = _require_non_bool_int(
            request_allowance, field_name="request_allowance"
        )
        if allowance < 0:
            raise ValueError("request_allowance must be non-negative")

        self._budget_total_cents = total_cents
        self._budget_spent_cents = 0
        self._compute_core_hours_allocated = allocated_core_hours
        self._compute_core_hours_used = 0.0
        self._request_allowance = allowance
        self._requests_used = 0
        self._line_items: list[dict[str, Any]] = []
        self._compute_charges: list[dict[str, Any]] = []
        self._clock: SimulatedClock | None = clock

    @classmethod
    def from_tier_spec(cls, tier_spec: Mapping[str, Any]) -> "ProjectLedger":
        """Construct a ledger from a world tier specification mapping."""
        if "budget_total_cents" in tier_spec:
            budget_kwargs: dict[str, Any] = {
                "budget_total_cents": tier_spec["budget_total_cents"]
            }
        elif "budget_cents" in tier_spec:
            budget_kwargs = {"budget_total_cents": tier_spec["budget_cents"]}
        else:
            budget_kwargs = {"budget_dollars": tier_spec["budget_dollars"]}

        compute_hours = tier_spec.get(
            "compute_core_hours_allocated", tier_spec.get("compute_core_hours", 0.0)
        )
        request_allowance = tier_spec.get("request_allowance", 0)
        return cls(
            **budget_kwargs,
            compute_core_hours_allocated=compute_hours,
            request_allowance=request_allowance,
        )

    @property
    def budget_total_cents(self) -> int:
        return self._budget_total_cents

    @property
    def budget_spent_cents(self) -> int:
        return self._budget_spent_cents

    @property
    def budget_remaining_cents(self) -> int:
        return self._budget_total_cents - self._budget_spent_cents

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
    def compute_exhausted(self) -> bool:
        return self.compute_core_hours_remaining <= _COMPUTE_EPSILON

    @property
    def request_allowance(self) -> int:
        return self._request_allowance

    @property
    def requests_used(self) -> int:
        return self._requests_used

    @property
    def requests_remaining(self) -> int:
        return max(0, self._request_allowance - self._requests_used)

    @property
    def requests_exhausted(self) -> bool:
        return self._requests_used >= self._request_allowance

    @property
    def line_items(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(copy.deepcopy(item) for item in self._line_items)

    @property
    def compute_charges(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(copy.deepcopy(item) for item in self._compute_charges)

    def charge_order(
        self,
        order_id: str,
        description: str,
        cost_cents: int,
        sim_time_iso: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Charge an order upfront when it starts; never refunded on failure or abort.

        Raises ``InsufficientFundsError`` before mutating any state if ``cost_cents``
        exceeds ``budget_remaining_cents``.
        """
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("order_id must be a non-empty string")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("description must be a non-empty string")
        cents = _require_non_bool_int(cost_cents, field_name="cost_cents")
        if cents < 0:
            raise ValueError("cost_cents must be non-negative")
        ts = _validate_iso_timestamp(sim_time_iso)

        remaining = self.budget_remaining_cents
        if cents > remaining:
            raise InsufficientFundsError(
                order_id=order_id,
                requested_cents=cents,
                remaining_cents=remaining,
            )

        self._budget_spent_cents += cents
        balance_after = self.budget_remaining_cents
        line_item: dict[str, Any] = {
            "entry_type": "order",
            "order_id": order_id,
            "sim_time_iso": ts,
            "description": description,
            "cost_cents": cents,
            "amount_dollars": cents_to_dollars_str(cents),
            "balance_after_cents": balance_after,
            "balance_after_dollars": cents_to_dollars_str(balance_after),
        }
        if metadata is not None:
            line_item["metadata"] = copy.deepcopy(dict(metadata))
        self._line_items.append(line_item)
        return copy.deepcopy(line_item)

    def charge_compute_core_hours(
        self,
        job_id: str,
        core_hours: float,
        sim_time_iso: str,
    ) -> dict[str, Any]:
        """Deduct background job core-hours from ``compute_core_hours_allocated``.

        Raises ``ComputeBudgetError`` before mutating state if the allocation is
        exhausted or insufficient for ``core_hours``.
        """
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        hours = _require_finite_non_negative_float(core_hours, field_name="core_hours")
        ts = _validate_iso_timestamp(sim_time_iso)

        remaining = self.compute_core_hours_remaining
        if hours > remaining + _COMPUTE_EPSILON:
            raise ComputeBudgetError(
                job_id=job_id,
                requested_core_hours=hours,
                remaining_core_hours=remaining,
            )

        new_used = self._compute_core_hours_used + hours
        if new_used > self._compute_core_hours_allocated:
            # Clamp tiny IEEE-754 accumulation drift within _COMPUTE_EPSILON.
            new_used = self._compute_core_hours_allocated
        self._compute_core_hours_used = new_used

        record: dict[str, Any] = {
            "job_id": job_id,
            "core_hours": hours,
            "sim_time_iso": ts,
            "remaining_core_hours": self.compute_core_hours_remaining,
        }
        self._compute_charges.append(record)
        return copy.deepcopy(record)

    def record_request(self) -> bool:
        """Increment ``requests_used`` toward ``request_allowance``; return ``requests_exhausted``."""
        self._requests_used += 1
        return self.requests_exhausted

    def bind_clock(self, clock: SimulatedClock) -> None:
        """Bind an optional ``SimulatedClock`` for statements called with ISO strings or ``None``."""
        self._clock = clock

    def statement(self, clock: SimulatedClock | str | None = None) -> LedgerSnapshot:
        """Return an immutable ``LedgerSnapshot`` aligned to ``clock`` or ``sim_time_iso``."""
        if clock is None:
            active_clock = self._clock
            sim_time_iso = active_clock.now_iso if active_clock is not None else ""
        elif isinstance(clock, str):
            active_clock = self._clock
            sim_time_iso = clock
        else:
            active_clock = clock
            sim_time_iso = clock.now_iso

        if active_clock is not None:
            hours_allocated = active_clock.hours_allocated
            hours_used = active_clock.hours_used
            hours_remaining = active_clock.hours_remaining
        else:
            hours_allocated = 0.0
            hours_used = 0.0
            hours_remaining = 0.0

        return LedgerSnapshot(
            sim_time_iso=sim_time_iso,
            budget_total_cents=self._budget_total_cents,
            budget_spent_cents=self._budget_spent_cents,
            budget_remaining_cents=self.budget_remaining_cents,
            hours_allocated=hours_allocated,
            hours_used=hours_used,
            hours_remaining=hours_remaining,
            compute_core_hours_allocated=self._compute_core_hours_allocated,
            compute_core_hours_used=self._compute_core_hours_used,
            compute_core_hours_remaining=self.compute_core_hours_remaining,
            requests_used=self._requests_used,
            request_allowance=self._request_allowance,
            line_items=self.line_items,
        )

    def snapshot_state(self) -> dict[str, Any]:
        """Serialize complete ledger state for atomic snapshot and resume."""
        return {
            "budget_total_cents": self._budget_total_cents,
            "budget_spent_cents": self._budget_spent_cents,
            "compute_core_hours_allocated": self._compute_core_hours_allocated,
            "compute_core_hours_used": self._compute_core_hours_used,
            "request_allowance": self._request_allowance,
            "requests_used": self._requests_used,
            "line_items": [copy.deepcopy(item) for item in self._line_items],
            "compute_charges": [copy.deepcopy(item) for item in self._compute_charges],
        }

    @classmethod
    def from_snapshot(cls, data: Mapping[str, Any]) -> "ProjectLedger":
        """Restore a ``ProjectLedger`` atomically from ``snapshot_state()`` data."""
        budget_total_cents = _require_non_bool_int(
            data["budget_total_cents"], field_name="budget_total_cents"
        )
        budget_spent_cents = _require_non_bool_int(
            data["budget_spent_cents"], field_name="budget_spent_cents"
        )
        if budget_spent_cents < 0 or budget_spent_cents > budget_total_cents:
            raise ValueError(
                "snapshot budget_spent_cents must satisfy 0 <= spent <= budget_total_cents"
            )

        compute_allocated = _require_finite_non_negative_float(
            data["compute_core_hours_allocated"],
            field_name="compute_core_hours_allocated",
        )
        compute_used = _require_finite_non_negative_float(
            data["compute_core_hours_used"],
            field_name="compute_core_hours_used",
        )
        if compute_used > compute_allocated + _COMPUTE_EPSILON:
            raise ValueError(
                "snapshot compute_core_hours_used exceeds compute_core_hours_allocated"
            )
        if compute_used > compute_allocated:
            compute_used = compute_allocated

        request_allowance = _require_non_bool_int(
            data["request_allowance"], field_name="request_allowance"
        )
        requests_used = _require_non_bool_int(
            data["requests_used"], field_name="requests_used"
        )
        if requests_used < 0:
            raise ValueError("snapshot requests_used must be non-negative")

        ledger = cls(
            budget_total_cents=budget_total_cents,
            compute_core_hours_allocated=compute_allocated,
            request_allowance=request_allowance,
        )
        ledger._budget_spent_cents = budget_spent_cents
        ledger._compute_core_hours_used = compute_used
        ledger._requests_used = requests_used
        ledger._line_items = [copy.deepcopy(dict(item)) for item in data.get("line_items", ())]
        ledger._compute_charges = [
            copy.deepcopy(dict(item)) for item in data.get("compute_charges", ())
        ]
        return ledger


__all__ = [
    "ComputeBudgetError",
    "InsufficientFundsError",
    "LedgerError",
    "ProjectLedger",
    "cents_to_dollars_str",
    "to_cents",
]
