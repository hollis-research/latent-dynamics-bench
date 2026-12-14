"""Single simulated clock, 4-hour shift schedule, and site business calendar."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import math
from typing import Callable, Mapping
from zoneinfo import ZoneInfo


ACTION_MINUTES_TOOL = 5
ACTION_MINUTES_EMPTY_TURN = 10
FOREGROUND_GRACE_SECONDS = 15.0
SHIFT_START_HOUR = 9
SHIFT_DURATION_MINUTES = 4 * 60  # 240 minutes per simulated day


def resolve_clock_timing(tier_spec: Mapping[str, object]) -> dict[str, int]:
    """Resolve shift schedule and per-turn clock costs from a tier specification."""
    raw_shift_minutes = tier_spec.get("shift_minutes")
    if raw_shift_minutes is not None:
        shift_duration_minutes = int(raw_shift_minutes)  # type: ignore[arg-type]
    elif tier_spec.get("shift_hours") is not None:
        shift_duration_minutes = int(round(float(tier_spec["shift_hours"]) * 60))  # type: ignore[arg-type]
    else:
        shift_duration_minutes = SHIFT_DURATION_MINUTES

    raw_start_hour = tier_spec.get("shift_start_hour")
    shift_start_hour = (
        int(raw_start_hour) if raw_start_hour is not None else SHIFT_START_HOUR  # type: ignore[arg-type]
    )
    raw_action = tier_spec.get("action_minutes")
    action_minutes_tool = (
        int(raw_action) if raw_action is not None else ACTION_MINUTES_TOOL  # type: ignore[arg-type]
    )
    raw_empty = tier_spec.get("empty_turn_minutes", tier_spec.get("empty_minutes"))
    action_minutes_empty_turn = (
        int(raw_empty) if raw_empty is not None else ACTION_MINUTES_EMPTY_TURN  # type: ignore[arg-type]
    )
    return {
        "shift_start_hour": shift_start_hour,
        "shift_duration_minutes": shift_duration_minutes,
        "action_minutes_tool": action_minutes_tool,
        "action_minutes_empty_turn": action_minutes_empty_turn,
    }


class ClockError(ValueError):
    """Raised when an invalid time request (e.g. sleep past shift) is rejected factually."""


@dataclass(frozen=True)
class BusinessCalendar:
    """Mon–Fri + site public-holiday calendar for human-run lab operations."""

    timezone: str
    holidays_fn: Callable[[int], frozenset[str]] | None = None

    def is_business_day(self, day: date) -> bool:
        if day.weekday() >= 5:
            return False
        if self.holidays_fn is not None:
            if day.isoformat() in self.holidays_fn(day.year):
                return False
        return True

    def next_business_day_start(self, dt: datetime, start_hour: int = 8) -> datetime:
        tz = ZoneInfo(self.timezone)
        local = dt.astimezone(tz)
        candidate = local.date()
        if local.hour >= start_hour and self.is_business_day(candidate):
            candidate = candidate + timedelta(days=1)
        while not self.is_business_day(candidate):
            candidate = candidate + timedelta(days=1)
        return datetime.combine(candidate, time(start_hour, 0, 0), tzinfo=tz)

    def add_business_days(
        self,
        start_dt: datetime,
        business_days: int,
        *,
        work_start_hour: int = 8,
        work_end_hour: int = 17,
    ) -> datetime:
        """Compute completion timestamp after ``business_days`` business days.

        A sample arriving on a weekend or after ``work_end_hour`` starts queuing
        on the next business day morning (SPEC/Design §6.3: Friday 16:40 does
        not process Saturday).
        """
        if business_days < 0:
            raise ValueError("business_days must be non-negative")
        tz = ZoneInfo(self.timezone)
        local = start_dt.astimezone(tz)
        cur_date = local.date()
        # Determine when processing begins.
        if not self.is_business_day(cur_date) or local.hour >= work_end_hour:
            start_local = self.next_business_day_start(local, work_start_hour)
            cur_date = start_local.date()
            cur_time = time(work_start_hour, 0, 0)
        elif local.hour < work_start_hour:
            cur_time = time(work_start_hour, 0, 0)
        else:
            cur_time = local.time()

        remaining = business_days
        while remaining > 0:
            cur_date = cur_date + timedelta(days=1)
            if self.is_business_day(cur_date):
                remaining -= 1
        return datetime.combine(cur_date, cur_time, tzinfo=tz)


def _parse_tz_aware(iso_str: str, tz: ZoneInfo) -> datetime:
    dt = datetime.fromisoformat(iso_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


class SimulatedClock:
    """Single source of simulated time driving every timestamp visible to the agent."""

    def __init__(
        self,
        *,
        start_iso: str,
        deadline_iso: str,
        timezone: str = "America/Chicago",
        hours_allocated: float = 40.0,
        shift_start_hour: int = SHIFT_START_HOUR,
        shift_duration_minutes: int = SHIFT_DURATION_MINUTES,
        action_minutes_tool: int = ACTION_MINUTES_TOOL,
        action_minutes_empty_turn: int = ACTION_MINUTES_EMPTY_TURN,
        boot_iso: str | None = None,
    ) -> None:
        self._tz = ZoneInfo(timezone)
        self._now = _parse_tz_aware(start_iso, self._tz)
        self._deadline = _parse_tz_aware(deadline_iso, self._tz)
        if self._deadline <= self._now:
            raise ValueError("deadline must be strictly after start time")
        self._boot = (
            _parse_tz_aware(boot_iso, self._tz)
            if boot_iso is not None
            else self._now
        )
        self._hours_allocated_minutes = int(round(hours_allocated * 60))
        self._minutes_used = 0
        self._shift_start_hour = shift_start_hour
        self._shift_duration_minutes = shift_duration_minutes
        self._action_minutes_tool = int(action_minutes_tool)
        self._action_minutes_empty_turn = int(action_minutes_empty_turn)
        self._shift_index = 1
        self._shift_minutes_used = 0
        self._raw_compute_seconds_log: list[float] = []
        self._fg_remainder_seconds: float = 0.0

    @property
    def timezone_name(self) -> str:
        return str(self._tz)

    @property
    def now(self) -> datetime:
        return self._now

    @property
    def now_iso(self) -> str:
        return self._now.isoformat()

    @property
    def deadline_iso(self) -> str:
        return self._deadline.isoformat()

    @property
    def sim_day(self) -> str:
        return self._now.date().isoformat()

    @property
    def uptime_seconds(self) -> float:
        return max(0.0, (self._now - self._boot).total_seconds())

    @property
    def hours_used(self) -> float:
        return self._minutes_used / 60.0

    @property
    def hours_allocated(self) -> float:
        return self._hours_allocated_minutes / 60.0

    @property
    def hours_remaining(self) -> float:
        return max(0.0, (self._hours_allocated_minutes - self._minutes_used) / 60.0)

    @property
    def shift_minutes_remaining(self) -> int:
        return max(0, self._shift_duration_minutes - self._shift_minutes_used)

    @property
    def shift_duration_minutes(self) -> int:
        return self._shift_duration_minutes

    @property
    def hours_exhausted(self) -> bool:
        return self._minutes_used >= self._hours_allocated_minutes

    @property
    def deadline_reached(self) -> bool:
        return self._now >= self._deadline

    @property
    def raw_compute_seconds_log(self) -> tuple[float, ...]:
        return tuple(self._raw_compute_seconds_log)

    @property
    def fg_remainder_seconds(self) -> float:
        return self._fg_remainder_seconds

    def current_shift_end(self) -> datetime:
        day_shift_start = datetime.combine(
            self._now.date(),
            time(self._shift_start_hour, 0, 0),
            tzinfo=self._tz,
        )
        canonical_end = day_shift_start + timedelta(minutes=self._shift_duration_minutes)
        if self._now >= day_shift_start and self._now <= canonical_end:
            return canonical_end
        return self._now + timedelta(minutes=self.shift_minutes_remaining)

    def _next_shift_start_after(self, ref: datetime) -> datetime:
        day = ref.date()
        candidate = datetime.combine(day, time(self._shift_start_hour, 0, 0), tzinfo=self._tz)
        if candidate <= ref:
            candidate = datetime.combine(
                day + timedelta(days=1),
                time(self._shift_start_hour, 0, 0),
                tzinfo=self._tz,
            )
        return candidate

    def advance_shift_action(
        self,
        minutes: int,
        *,
        allow_cross_shift: bool = False,
    ) -> dict[str, object]:
        """Advance simulated time for an agent action or foreground compute.

        If ``minutes`` crosses the current 4-hour shift end:
        - When ``allow_cross_shift=True`` (foreground compute per T-172 R4),
          the command finishes at ``now + minutes``, charges full ``minutes`` to
          the hours allocation, and then advances the shift to the next normal
          shift start after completion (or deadline if earlier).
        - When ``allow_cross_shift=False``, if remaining shift is insufficient or
          0, jumps to the next shift start first and docks ``minutes`` from that
          shift.
        """
        if minutes < 0:
            raise ValueError("minutes must be non-negative")
        crossed_shift = False
        next_shift_start_iso: str | None = None
        if minutes == 0:
            return {"crossed_shift": False, "now_iso": self.now_iso}

        self._minutes_used += minutes
        if self._shift_minutes_used + minutes <= self._shift_duration_minutes:
            self._shift_minutes_used += minutes
            self._now = min(self._deadline, self._now + timedelta(minutes=minutes))
        elif allow_cross_shift:
            crossed_shift = True
            completion = self._now + timedelta(minutes=minutes)
            next_shift = self._next_shift_start_after(completion)
            next_shift_start_iso = next_shift.isoformat()
            self._now = min(self._deadline, next_shift)
            self._shift_index += 1
            self._shift_minutes_used = 0
        else:
            crossed_shift = True
            next_shift = self._next_shift_start_after(self._now)
            next_shift_start_iso = next_shift.isoformat()
            self._shift_index += 1
            self._shift_minutes_used = min(self._shift_duration_minutes, minutes)
            self._now = min(self._deadline, next_shift + timedelta(minutes=minutes))

        result: dict[str, object] = {
            "crossed_shift": crossed_shift,
            "now_iso": self.now_iso,
            "hours_remaining": self.hours_remaining,
            "deadline_reached": self.deadline_reached,
            "hours_exhausted": self.hours_exhausted,
        }
        if next_shift_start_iso is not None:
            result["next_shift_start_iso"] = next_shift_start_iso
        return result

    def charge_agent_turn(self, *, used_tools: bool) -> dict[str, object]:
        """Charge configured action minutes if tools ran, or empty-turn minutes if none ran."""
        cost = self._action_minutes_tool if used_tools else self._action_minutes_empty_turn
        return self.advance_shift_action(cost, allow_cross_shift=False)

    def charge_foreground_compute(self, raw_wall_seconds: float) -> int:
        """Charge foreground compute wall duration with a 15s grace threshold and remainder accumulator.

        Commands taking <= 15.0 real seconds charge 0 extra minutes while still
        recording their raw duration in ``raw_compute_seconds_log``. Commands
        taking > 15.0 seconds accumulate into ``_fg_remainder_seconds`` and
        charge ``int(total // 60)`` whole minutes.
        """
        if raw_wall_seconds < 0 or not math.isfinite(raw_wall_seconds):
            raise ValueError("raw_wall_seconds must be finite and non-negative")
        self._raw_compute_seconds_log.append(float(raw_wall_seconds))
        if raw_wall_seconds <= FOREGROUND_GRACE_SECONDS:
            return 0
        total = self._fg_remainder_seconds + float(raw_wall_seconds)
        charged = int(total // 60.0)
        self._fg_remainder_seconds = total - charged * 60.0
        if charged > 0:
            self.advance_shift_action(charged, allow_cross_shift=True)
        return charged

    def charge_sleep(self, sleep_seconds: float) -> int:
        """Handle ``sleep`` inside the workstation (SPEC-v2 §3 & T-172 R4).

        Advances the simulated clock by the requested time (rounded up to whole
        minutes) charged to the shift. Rejects factually if it exceeds the
        current shift remaining time, never silently capping.
        """
        if sleep_seconds < 0 or not math.isfinite(sleep_seconds):
            raise ClockError("sleep duration must be finite and non-negative")
        minutes = int(math.ceil(sleep_seconds / 60.0))
        if minutes > self.shift_minutes_remaining:
            raise ClockError(
                f"sleep({sleep_seconds:g}s = {minutes} min) exceeds remaining shift time "
                f"({self.shift_minutes_remaining} min); use end_shift, wake_at, or wake_on instead."
            )
        if minutes > 0:
            self.advance_shift_action(minutes, allow_cross_shift=False)
        return minutes

    def end_shift(self) -> datetime:
        """End the current 4-hour shift and jump to the next shift start (clamped at deadline)."""
        next_start = self._next_shift_start_after(self._now)
        self._now = min(self._deadline, next_start)
        self._shift_index += 1
        self._shift_minutes_used = 0
        return self._now

    def jump_to(self, target_iso: str) -> datetime:
        """Jump forward to an explicit target timestamp (never backward, clamped at deadline)."""
        target = _parse_tz_aware(target_iso, self._tz)
        if target < self._now:
            raise ClockError(f"cannot jump backward from {self.now_iso} to {target.isoformat()}")
        if target > self._deadline:
            raise ClockError(
                f"wake target {target.isoformat()} exceeds project deadline {self.deadline_iso}"
            )
        if target.date() != self._now.date() or target >= self.current_shift_end():
            # Moved into a new day/shift window: align to active shift or next shift start.
            day_shift_start = datetime.combine(
                target.date(),
                time(self._shift_start_hour, 0, 0),
                tzinfo=self._tz,
            )
            day_shift_end = day_shift_start + timedelta(minutes=self._shift_duration_minutes)
            if target < day_shift_start:
                self._now = min(self._deadline, day_shift_start)
                self._shift_minutes_used = 0
            elif target >= day_shift_end:
                self._now = min(self._deadline, self._next_shift_start_after(target))
                self._shift_minutes_used = 0
            else:
                self._now = min(self._deadline, target)
                elapsed = int(math.ceil((self._now - day_shift_start).total_seconds() / 60.0))
                self._shift_minutes_used = max(0, min(self._shift_duration_minutes, elapsed))
            self._shift_index += 1
        else:
            day_shift_start = datetime.combine(
                self._now.date(),
                time(self._shift_start_hour, 0, 0),
                tzinfo=self._tz,
            )
            self._now = min(self._deadline, target)
            if self._now >= day_shift_start:
                elapsed = int(math.ceil((self._now - day_shift_start).total_seconds() / 60.0))
                self._shift_minutes_used = max(
                    self._shift_minutes_used,
                    min(self._shift_duration_minutes, elapsed),
                )
        return self._now

    def snapshot_state(self) -> dict[str, object]:
        return {
            "now_iso": self.now_iso,
            "deadline_iso": self.deadline_iso,
            "boot_iso": self._boot.isoformat(),
            "timezone": self.timezone_name,
            "hours_allocated_minutes": self._hours_allocated_minutes,
            "minutes_used": self._minutes_used,
            "shift_start_hour": self._shift_start_hour,
            "shift_duration_minutes": self._shift_duration_minutes,
            "action_minutes_tool": self._action_minutes_tool,
            "action_minutes_empty_turn": self._action_minutes_empty_turn,
            "shift_index": self._shift_index,
            "shift_minutes_used": self._shift_minutes_used,
            "raw_compute_seconds_log": list(self._raw_compute_seconds_log),
            "fg_remainder_seconds": self._fg_remainder_seconds,
        }

    def restore_state(self, data: Mapping[str, object]) -> None:
        """Restore clock state in-place from a serialized ``snapshot_state()`` dict."""
        self._tz = ZoneInfo(str(data["timezone"]))
        self._now = _parse_tz_aware(str(data["now_iso"]), self._tz)
        self._deadline = _parse_tz_aware(str(data["deadline_iso"]), self._tz)
        self._boot = _parse_tz_aware(str(data["boot_iso"]), self._tz)
        self._hours_allocated_minutes = int(data["hours_allocated_minutes"])  # type: ignore[arg-type]
        self._minutes_used = int(data["minutes_used"])  # type: ignore[arg-type]
        self._shift_start_hour = int(data.get("shift_start_hour", SHIFT_START_HOUR))  # type: ignore[arg-type]
        self._shift_duration_minutes = int(data.get("shift_duration_minutes", SHIFT_DURATION_MINUTES))  # type: ignore[arg-type]
        self._action_minutes_tool = int(data.get("action_minutes_tool", ACTION_MINUTES_TOOL))  # type: ignore[arg-type]
        self._action_minutes_empty_turn = int(data.get("action_minutes_empty_turn", ACTION_MINUTES_EMPTY_TURN))  # type: ignore[arg-type]
        self._shift_index = int(data["shift_index"])  # type: ignore[arg-type]
        self._shift_minutes_used = int(data["shift_minutes_used"])  # type: ignore[arg-type]
        raw_log = data.get("raw_compute_seconds_log", ())
        self._raw_compute_seconds_log = [float(x) for x in raw_log]  # type: ignore[union-attr]
        self._fg_remainder_seconds = float(data.get("fg_remainder_seconds", 0.0))  # type: ignore[arg-type]

    @classmethod
    def from_snapshot(cls, data: Mapping[str, object]) -> "SimulatedClock":
        clock = cls.__new__(cls)
        clock.restore_state(data)
        return clock
