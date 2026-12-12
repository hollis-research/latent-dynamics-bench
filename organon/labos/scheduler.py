"""Deterministic budget-fraction checkpoint and wipe scheduling primitives."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from threading import RLock
from typing import Iterable, Sequence


class ScheduleError(ValueError):
    """Raised for invalid schedule definitions or meter values."""


def _decimal(value: Decimal | int | float | str) -> Decimal:
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ScheduleError(f"invalid decimal value {value!r}") from exc
    if not result.is_finite():
        raise ScheduleError("schedule values must be finite")
    return result


@dataclass(frozen=True, order=True)
class ScheduledEvent:
    threshold: Decimal
    order: int
    event_id: str
    kind: str
    phase: str = ""

    def __post_init__(self) -> None:
        if not Decimal("0") <= self.threshold <= Decimal("1"):
            raise ScheduleError("event threshold must lie between zero and one")
        if not self.event_id or not self.kind:
            raise ScheduleError("event_id and kind are required")


class BudgetScheduler:
    """Emit each event exactly once as campaign spend crosses its threshold."""

    def __init__(self, events: Iterable[ScheduledEvent]) -> None:
        ordered = tuple(sorted(events))
        identifiers = [event.event_id for event in ordered]
        if len(set(identifiers)) != len(identifiers):
            raise ScheduleError("scheduled event IDs must be unique")
        self.events = ordered
        self._emitted: set[str] = set()
        self._highest_fraction = Decimal("0")
        self._lock = RLock()

    @classmethod
    def v0(
        cls,
        *,
        checkpoint_fractions: Sequence[Decimal | int | float | str] = (
            Decimal("0.25"),
            Decimal("0.50"),
            Decimal("1.00"),
        ),
        director_wipe_fraction: Decimal | int | float | str | None = Decimal("0.50"),
    ) -> "BudgetScheduler":
        wipe = None if director_wipe_fraction is None else _decimal(director_wipe_fraction)
        if wipe is not None and not Decimal("0") < wipe < Decimal("1"):
            raise ScheduleError("director wipe must occur strictly within the budget")
        checkpoints = sorted({_decimal(value) for value in checkpoint_fractions})
        if any(not Decimal("0") < value <= Decimal("1") for value in checkpoints):
            raise ScheduleError("checkpoint fractions must be greater than zero")

        events: list[ScheduledEvent] = []
        order = 0
        for fraction in checkpoints:
            if fraction == wipe:
                events.extend(
                    [
                        ScheduledEvent(
                            fraction,
                            order,
                            f"checkpoint-{fraction}-pre-wipe",
                            "checkpoint",
                            "pre_wipe",
                        ),
                        ScheduledEvent(
                            fraction,
                            order + 1,
                            f"director-wipe-{fraction}",
                            "director_wipe",
                            "wipe",
                        ),
                        ScheduledEvent(
                            fraction,
                            order + 2,
                            f"checkpoint-{fraction}-post-wipe",
                            "checkpoint",
                            "post_wipe",
                        ),
                    ]
                )
                order += 3
            else:
                events.append(
                    ScheduledEvent(
                        fraction,
                        order,
                        f"checkpoint-{fraction}",
                        "checkpoint",
                        "budget",
                    )
                )
                order += 1
        if wipe is not None and wipe not in checkpoints:
            events.extend(
                [
                    ScheduledEvent(
                        wipe,
                        order,
                        f"checkpoint-{wipe}-pre-wipe",
                        "checkpoint",
                        "pre_wipe",
                    ),
                    ScheduledEvent(
                        wipe,
                        order + 1,
                        f"director-wipe-{wipe}",
                        "director_wipe",
                        "wipe",
                    ),
                    ScheduledEvent(
                        wipe,
                        order + 2,
                        f"checkpoint-{wipe}-post-wipe",
                        "checkpoint",
                        "post_wipe",
                    ),
                ]
            )
        return cls(events)

    @property
    def emitted(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                event.event_id for event in self.events if event.event_id in self._emitted
            )

    @property
    def pending(self) -> tuple[ScheduledEvent, ...]:
        with self._lock:
            return tuple(
                event for event in self.events if event.event_id not in self._emitted
            )

    def claim_wipe_group(self) -> tuple[ScheduledEvent, ...]:
        """Claim the wipe and its bracketing checkpoints regardless of spend.

        The wipe is scheduled against budget fraction, but a campaign that
        declares completion after a handful of rounds never spends enough to
        reach it - so the entrants least likely to have written anything down
        were exactly the ones whose memory was never tested.  This lets a
        round-count trigger claim the same events, once, in schedule order.
        Any already-emitted member is skipped, so budget and rounds cannot both
        fire the wipe.
        """

        with self._lock:
            if any(
                event.kind == "director_wipe" and event.event_id in self._emitted
                for event in self.events
            ):
                return ()
            group = tuple(
                event
                for event in self.events
                if event.phase in {"pre_wipe", "wipe", "post_wipe"}
                and event.event_id not in self._emitted
            )
            self._emitted.update(event.event_id for event in group)
            return group

    def poll(
        self,
        *,
        spent_credits: Decimal | int | float | str,
        total_credits: Decimal | int | float | str,
    ) -> tuple[ScheduledEvent, ...]:
        spent = _decimal(spent_credits)
        total = _decimal(total_credits)
        if total <= 0:
            raise ScheduleError("total credits must be positive")
        if spent < 0:
            raise ScheduleError("spent credits cannot be negative")
        fraction = min(spent / total, Decimal("1"))
        with self._lock:
            if fraction < self._highest_fraction:
                raise ScheduleError("campaign spend cannot move backwards")
            self._highest_fraction = fraction
            due = tuple(
                event
                for event in self.events
                if event.event_id not in self._emitted
                and event.threshold <= fraction
            )
            self._emitted.update(event.event_id for event in due)
            return due

    def reset(self) -> None:
        with self._lock:
            self._emitted.clear()
            self._highest_fraction = Decimal("0")
