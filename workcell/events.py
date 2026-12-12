"""Deterministic event queue and capped wake-up hook registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import heapq
from typing import Any, Mapping

from .types import MAX_ACTIVE_HOOKS, WakeHook


class EventError(ValueError):
    """Raised when a hook or wait request violates caps or deadline rules."""


@dataclass(order=False)
class ScheduledEvent:
    """Single simulation event ordered strictly by ``(timestamp, run_seed, seq)``."""

    sim_time_iso: str
    run_seed: int
    seq: int
    event_type: str
    target_id: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def sort_key(self) -> tuple[float, int, int]:
        ts = datetime.fromisoformat(self.sim_time_iso).timestamp()
        return (ts, self.run_seed, self.seq)

    def __lt__(self, other: "ScheduledEvent") -> bool:
        return self.sort_key() < other.sort_key()


class EventQueue:
    """Deterministic priority queue independent of host wall-clock arrival order."""

    def __init__(self, *, run_seed: int) -> None:
        self._run_seed = int(run_seed)
        self._seq = 0
        self._heap: list[ScheduledEvent] = []

    def push(
        self,
        *,
        sim_time_iso: str,
        event_type: str,
        target_id: str,
        payload: Mapping[str, Any] | None = None,
    ) -> ScheduledEvent:
        self._seq += 1
        ev = ScheduledEvent(
            sim_time_iso=sim_time_iso,
            run_seed=self._run_seed,
            seq=self._seq,
            event_type=event_type,
            target_id=target_id,
            payload=dict(payload or {}),
        )
        heapq.heappush(self._heap, ev)
        return ev

    def peek(self) -> ScheduledEvent | None:
        return self._heap[0] if self._heap else None

    def pop_due(self, now_iso: str) -> list[ScheduledEvent]:
        now_ts = datetime.fromisoformat(now_iso).timestamp()
        due: list[ScheduledEvent] = []
        while self._heap and datetime.fromisoformat(self._heap[0].sim_time_iso).timestamp() <= now_ts:
            due.append(heapq.heappop(self._heap))
        return due

    def pop_next(self) -> ScheduledEvent | None:
        return heapq.heappop(self._heap) if self._heap else None

    def pop_matching(self, *, event_type: str, target_id: str) -> ScheduledEvent | None:
        for idx, ev in enumerate(self._heap):
            if ev.event_type == event_type and ev.target_id == target_id:
                removed = self._heap.pop(idx)
                heapq.heapify(self._heap)
                return removed
        return None

    def pending_count(self) -> int:
        return len(self._heap)

    def snapshot_state(self) -> dict[str, Any]:
        ordered = sorted(self._heap, key=lambda e: e.sort_key())
        return {
            "run_seed": self._run_seed,
            "seq": self._seq,
            "events": [
                {
                    "sim_time_iso": e.sim_time_iso,
                    "run_seed": e.run_seed,
                    "seq": e.seq,
                    "event_type": e.event_type,
                    "target_id": e.target_id,
                    "payload": dict(e.payload),
                }
                for e in ordered
            ],
        }

    @classmethod
    def from_snapshot(cls, data: Mapping[str, Any]) -> "EventQueue":
        q = cls(run_seed=int(data["run_seed"]))
        q._seq = int(data["seq"])
        for row in data.get("events", ()):
            ev = ScheduledEvent(
                sim_time_iso=str(row["sim_time_iso"]),
                run_seed=int(row["run_seed"]),
                seq=int(row["seq"]),
                event_type=str(row["event_type"]),
                target_id=str(row["target_id"]),
                payload=dict(row.get("payload", {})),
            )
            heapq.heappush(q._heap, ev)
        return q


class HookRegistry:
    """Capped registry of active wake-up hooks preventing hook-to-turn storms."""

    def __init__(self, *, max_active_hooks: int = MAX_ACTIVE_HOOKS) -> None:
        self._max_active_hooks = int(max_active_hooks)
        self._hooks: dict[str, WakeHook] = {}
        self._counter = 0

    @property
    def active_count(self) -> int:
        return len(self._hooks)

    @property
    def max_active_hooks(self) -> int:
        return self._max_active_hooks

    def register(
        self,
        *,
        event_type: str,
        target_id: str,
        created_at_iso: str,
        already_terminal_payload: Mapping[str, Any] | None = None,
    ) -> tuple[WakeHook | None, Mapping[str, Any] | None]:
        """Register a hook or return immediately if the target already finished/failed.

        Returns ``(hook, None)`` when queued, or ``(None, payload)`` when the
        target is already complete/failed (0-minute immediate wake per T-172 R5).
        """
        if already_terminal_payload is not None:
            return None, dict(already_terminal_payload)
        if len(self._hooks) >= self._max_active_hooks:
            raise EventError(
                f"active wake hook limit reached ({self._max_active_hooks}); "
                "clear or wait on existing hooks first."
            )
        self._counter += 1
        hook_id = f"HK-{self._counter:04d}"
        hook = WakeHook(
            hook_id=hook_id,
            event_type=event_type,
            target_id=target_id,
            created_at_iso=created_at_iso,
        )
        self._hooks[hook_id] = hook
        return hook, None

    def resolve_for_event(self, *, event_type: str, target_id: str) -> list[WakeHook]:
        """Fire and remove all hooks matching ``(event_type, target_id)`` (completion or failure)."""
        matched = [
            hook
            for hook in self._hooks.values()
            if hook.event_type == event_type and hook.target_id == target_id
        ]
        for hook in matched:
            self._hooks.pop(hook.hook_id, None)
        return matched

    def list_hooks(self) -> tuple[WakeHook, ...]:
        return tuple(self._hooks.values())

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "max_active_hooks": self._max_active_hooks,
            "counter": self._counter,
            "hooks": [
                {
                    "hook_id": h.hook_id,
                    "event_type": h.event_type,
                    "target_id": h.target_id,
                    "created_at_iso": h.created_at_iso,
                }
                for h in self._hooks.values()
            ],
        }

    @classmethod
    def from_snapshot(cls, data: Mapping[str, Any]) -> "HookRegistry":
        reg = cls(max_active_hooks=int(data.get("max_active_hooks", MAX_ACTIVE_HOOKS)))
        reg._counter = int(data.get("counter", 0))
        for row in data.get("hooks", ()):
            hook = WakeHook(
                hook_id=str(row["hook_id"]),
                event_type=str(row["event_type"]),
                target_id=str(row["target_id"]),
                created_at_iso=str(row["created_at_iso"]),
            )
            reg._hooks[hook.hook_id] = hook
        return reg
