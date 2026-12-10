"""Unit tests for SimulatedClock, BusinessCalendar, EventQueue, and HookRegistry."""

from __future__ import annotations

from datetime import datetime
import pytest

from workcell.clock import BusinessCalendar, ClockError, SimulatedClock
from workcell.events import EventError, EventQueue, HookRegistry


def test_business_calendar_skips_weekends_after_hours_and_holidays() -> None:
    cal = BusinessCalendar(
        timezone="America/Chicago",
        holidays_fn=lambda y: frozenset({f"{y}-05-26"}),
    )
    # Friday 16:40 (< 17:00) starts same-day business hours; +2 biz days skipping Mon holiday = Wed 2031-05-28
    fri_late = datetime.fromisoformat("2031-05-23T16:40:00-05:00")
    ready_before_close = cal.add_business_days(fri_late, 2)
    assert ready_before_close.date().isoformat() == "2031-05-28"
    assert ready_before_close.hour == 16
    assert ready_before_close.minute == 40

    # Friday 17:10 (>= 17:00) starts Tuesday 08:00 -> +2 business days = Thursday 2031-05-29 08:00
    fri_after_close = datetime.fromisoformat("2031-05-23T17:10:00-05:00")
    ready_after_close = cal.add_business_days(fri_after_close, 2)
    assert ready_after_close.date().isoformat() == "2031-05-29"
    assert ready_after_close.hour == 8


def test_clock_action_costs_and_cross_shift_compute() -> None:
    clock = SimulatedClock(
        start_iso="2031-05-01T09:00:00-05:00",
        deadline_iso="2031-05-10T17:00:00-05:00",
        hours_allocated=10.0,
    )
    clock.charge_agent_turn(used_tools=True)
    assert clock.now_iso.startswith("2031-05-01T09:05:00")
    clock.charge_agent_turn(used_tools=False)
    assert clock.now_iso.startswith("2031-05-01T09:15:00")

    # Advance near shift end (225 min remaining of 240; 15 used)
    clock.advance_shift_action(215, allow_cross_shift=False)
    assert clock.shift_minutes_remaining == 10

    # Cross-shift foreground compute (1200s = 20 min) finishes at 13:10 -> jumps to next day 09:00
    charged = clock.charge_foreground_compute(1200.0)
    assert charged == 20
    assert clock.now_iso.startswith("2031-05-02T09:00:00")
    assert clock.shift_minutes_remaining == 240


def test_clock_sleep_past_shift_rejected_factually() -> None:
    clock = SimulatedClock(
        start_iso="2031-05-01T12:50:00-05:00",
        deadline_iso="2031-05-10T17:00:00-05:00",
        hours_allocated=10.0,
    )
    clock.advance_shift_action(230, allow_cross_shift=False)
    assert clock.shift_minutes_remaining == 10
    with pytest.raises(ClockError, match="wake_at"):
        clock.charge_sleep(900.0)  # 15 min > 10 min remaining
    assert clock.charge_sleep(300.0) == 5
    assert clock.shift_minutes_remaining == 5


def test_clock_jump_to_naive_deadline_clamp_and_snapshot_at_deadline() -> None:
    clock = SimulatedClock(
        start_iso="2031-05-01T09:00:00-05:00",
        deadline_iso="2031-05-02T08:30:00-05:00",
        hours_allocated=10.0,
    )
    # Naive target before 09:00 on deadline day clamps to 08:30 deadline
    dt = clock.jump_to("2031-05-02T08:00:00")
    assert dt.isoformat() == "2031-05-02T08:30:00-05:00"
    assert clock.deadline_reached

    snap = clock.snapshot_state()
    restored = SimulatedClock.from_snapshot(snap)
    assert restored.now_iso == clock.now_iso
    assert restored.deadline_reached


def test_event_queue_ordering_and_hook_registry_guards() -> None:
    q = EventQueue(run_seed=42)
    q.push(sim_time_iso="2031-05-02T10:00:00-05:00", event_type="order_complete", target_id="ORD-2")
    q.push(sim_time_iso="2031-05-01T10:00:00-05:00", event_type="order_complete", target_id="ORD-1")
    due = q.pop_due("2031-05-01T12:00:00-05:00")
    assert [e.target_id for e in due] == ["ORD-1"]

    reg = HookRegistry(max_active_hooks=2)
    h, imm = reg.register(
        event_type="order",
        target_id="ORD-DONE",
        created_at_iso="2031-05-01T09:00:00-05:00",
        already_terminal_payload={"status": "failed"},
    )
    assert h is None and imm == {"status": "failed"}

    reg.register(event_type="order", target_id="ORD-A", created_at_iso="2031-05-01T09:00:00-05:00")
    reg.register(event_type="order", target_id="ORD-B", created_at_iso="2031-05-01T09:05:00-05:00")
    with pytest.raises(EventError, match="limit reached"):
        reg.register(event_type="order", target_id="ORD-C", created_at_iso="2031-05-01T09:10:00-05:00")
