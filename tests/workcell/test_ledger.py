"""Unit and integration tests for ``workcell.ledger``."""

from __future__ import annotations

from decimal import Decimal
import json
import re

import pytest

from tests.workcell.stub_world import StubWorldPlugin
from workcell.clock import SimulatedClock
from workcell.ledger import (
    ComputeBudgetError,
    InsufficientFundsError,
    LedgerError,
    ProjectLedger,
    cents_to_dollars_str,
    to_cents,
)
from workcell.types import LedgerSnapshot


BANNED_TOKENS_RE = re.compile(
    r"(?i)(?<![a-z0-9_])(?:shiftwork|organon|workcell|labos|hidden\s+dynamics|blank\s+bench|a-lab)(?![a-z0-9_])"
)


def _make_clock() -> SimulatedClock:
    return SimulatedClock(
        start_iso="2031-05-01T09:00:00-05:00",
        deadline_iso="2031-05-22T09:00:00-05:00",
        timezone="America/Chicago",
        hours_allocated=24.0,
    )


def test_exact_cents_arithmetic_and_formatting() -> None:
    assert to_cents(0.1) + to_cents(0.2) == to_cents(0.3) == 30
    assert to_cents("96000.00") == 9_600_000
    assert to_cents(Decimal("10.005")) == 1001
    assert cents_to_dollars_str(9_600_000) == "$96,000.00"
    assert cents_to_dollars_str(30) == "$0.30"
    assert cents_to_dollars_str(-125) == "-$1.25"

    ledger = ProjectLedger(
        budget_dollars="96000.00",
        compute_core_hours_allocated=12.5,
        request_allowance=160,
    )
    assert ledger.budget_total_cents == 9_600_000
    assert ledger.budget_spent_cents == 0
    assert ledger.budget_remaining_cents == 9_600_000


def test_constructor_validation_and_tier_spec_factory() -> None:
    with pytest.raises(ValueError, match="either"):
        ProjectLedger(budget_total_cents=100, budget_dollars=1.0)
    with pytest.raises(ValueError, match="required"):
        ProjectLedger()
    with pytest.raises(TypeError):
        ProjectLedger(budget_total_cents=100.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ProjectLedger(budget_total_cents=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProjectLedger(budget_total_cents=-1)
    with pytest.raises(ValueError):
        ProjectLedger(budget_total_cents=100, compute_core_hours_allocated=-0.1)
    with pytest.raises(ValueError):
        ProjectLedger(budget_total_cents=100, request_allowance=-1)

    stub = StubWorldPlugin()
    ledger = ProjectLedger.from_tier_spec(stub.tier_spec("L1"))
    assert ledger.budget_total_cents == 1_000_000
    assert ledger.compute_core_hours_allocated == 10.0
    assert ledger.request_allowance == 120


def test_charge_order_exact_spend_and_overspend_rejection_no_mutation() -> None:
    ledger = ProjectLedger(
        budget_total_cents=50_000,
        compute_core_hours_allocated=5.0,
        request_allowance=20,
    )
    ts1 = "2031-05-01T09:05:00-05:00"
    ts2 = "2031-05-01T09:10:00-05:00"

    meta = {"order_type": "quick_probe", "vessel": "V1"}
    item1 = ledger.charge_order("ORD-0001", "Quick probe run", 10_000, ts1, metadata=meta)
    meta["vessel"] = "MUTATED"
    item1["description"] = "MUTATED"

    assert ledger.budget_spent_cents == 10_000
    assert ledger.budget_remaining_cents == 40_000
    assert ledger.line_items[0]["metadata"]["vessel"] == "V1"
    assert ledger.line_items[0]["description"] == "Quick probe run"

    # Attempt an overspend: must fail factually BEFORE mutating balance or line_items.
    with pytest.raises(InsufficientFundsError) as exc_info:
        ledger.charge_order("ORD-0002", "Oversized order", 40_001, ts2)

    err = exc_info.value
    assert isinstance(err, LedgerError)
    assert isinstance(err, ValueError)
    assert err.order_id == "ORD-0002"
    assert err.requested_cents == 40_001
    assert err.remaining_cents == 40_000
    msg = str(err)
    assert "$400.01" in msg
    assert "$400.00" in msg
    assert BANNED_TOKENS_RE.search(msg) is None

    # Verify zero partial mutation after rejected charge.
    assert ledger.budget_spent_cents == 10_000
    assert ledger.budget_remaining_cents == 40_000
    assert len(ledger.line_items) == 1

    # Exact remaining balance (down to $0.00) must succeed.
    ledger.charge_order("ORD-0003", "Exact final assay", 40_000, ts2)
    assert ledger.budget_spent_cents == 50_000
    assert ledger.budget_remaining_cents == 0

    # Any positive charge at $0.00 remaining is rejected.
    with pytest.raises(InsufficientFundsError):
        ledger.charge_order("ORD-0004", "One cent over", 1, ts2)
    assert ledger.budget_remaining_cents == 0
    assert len(ledger.line_items) == 2


def test_upfront_charge_persists_on_failed_aborted_unfinished_runs() -> None:
    ledger = ProjectLedger(budget_dollars=1000.0, compute_core_hours_allocated=2.0, request_allowance=10)
    ts = "2031-05-01T09:15:00-05:00"

    ledger.charge_order(
        "ORD-FAIL",
        "Bench reactor run (failed mid-batch)",
        40_000,
        ts,
        metadata={"outcome": "failed"},
    )
    ledger.charge_order(
        "ORD-UNFIN",
        "Slow human assay (unfinished at deadline)",
        40_000,
        ts,
        metadata={"outcome": "unfinished"},
    )

    assert ledger.budget_spent_cents == 80_000
    assert ledger.budget_remaining_cents == 20_000
    assert not hasattr(ledger, "refund_order")


def test_charge_order_input_validation() -> None:
    ledger = ProjectLedger(budget_total_cents=10_000)
    ts = "2031-05-01T09:05:00-05:00"

    with pytest.raises(ValueError):
        ledger.charge_order("", "desc", 100, ts)
    with pytest.raises(ValueError):
        ledger.charge_order("ORD-1", "  ", 100, ts)
    with pytest.raises(TypeError):
        ledger.charge_order("ORD-1", "desc", 10.0, ts)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ledger.charge_order("ORD-1", "desc", True, ts)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ledger.charge_order("ORD-1", "desc", -5, ts)
    with pytest.raises(ValueError):
        ledger.charge_order("ORD-1", "desc", 100, "not-a-timestamp")


def test_compute_core_hours_deduction_float_precision_and_exhaustion() -> None:
    ledger = ProjectLedger(
        budget_total_cents=10_000,
        compute_core_hours_allocated=0.3,
        request_allowance=10,
    )
    ts = "2031-05-01T09:20:00-05:00"

    # 3 * 0.1 must succeed cleanly despite binary float representation (0.30000000000000004).
    ledger.charge_compute_core_hours("JOB-1", 0.1, ts)
    ledger.charge_compute_core_hours("JOB-2", 0.1, ts)
    ledger.charge_compute_core_hours("JOB-3", 0.1, ts)

    assert ledger.compute_core_hours_used == pytest.approx(0.3, abs=1e-12)
    assert ledger.compute_core_hours_remaining == 0.0
    assert ledger.compute_exhausted is True

    with pytest.raises(ComputeBudgetError) as exc_info:
        ledger.charge_compute_core_hours("JOB-4", 0.05, ts)

    err = exc_info.value
    assert isinstance(err, LedgerError)
    assert err.job_id == "JOB-4"
    assert err.requested_core_hours == pytest.approx(0.05)
    assert err.remaining_core_hours == 0.0
    msg = str(err)
    assert "0.0500" in msg
    assert "0.0000" in msg
    assert BANNED_TOKENS_RE.search(msg) is None
    assert len(ledger.compute_charges) == 3

    # Reject invalid compute inputs without mutation.
    with pytest.raises(ValueError):
        ledger.charge_compute_core_hours("JOB-5", float("nan"), ts)
    with pytest.raises(ValueError):
        ledger.charge_compute_core_hours("JOB-5", -1.0, ts)
    with pytest.raises(TypeError):
        ledger.charge_compute_core_hours("JOB-5", True, ts)  # type: ignore[arg-type]


def test_request_allowance_backstop() -> None:
    ledger = ProjectLedger(budget_total_cents=10_000, request_allowance=3)
    assert ledger.requests_used == 0
    assert ledger.requests_remaining == 3
    assert ledger.requests_exhausted is False

    assert ledger.record_request() is False
    assert ledger.requests_used == 1
    assert ledger.requests_remaining == 2

    assert ledger.record_request() is False
    assert ledger.requests_used == 2
    assert ledger.requests_remaining == 1

    assert ledger.record_request() is True
    assert ledger.requests_used == 3
    assert ledger.requests_remaining == 0
    assert ledger.requests_exhausted is True

    # Subsequent calls remain exhausted and never produce negative remaining count.
    assert ledger.record_request() is True
    assert ledger.requests_used == 4
    assert ledger.requests_remaining == 0

    zero_ledger = ProjectLedger(budget_total_cents=10_000, request_allowance=0)
    assert zero_ledger.requests_exhausted is True


def test_statement_returns_itemized_ledger_snapshot_with_clock() -> None:
    clock = _make_clock()
    ledger = ProjectLedger(
        budget_dollars=96_000.0,
        compute_core_hours_allocated=20.0,
        request_allowance=200,
    )

    clock.charge_agent_turn(used_tools=True)  # +5 min
    ledger.record_request()
    ledger.charge_order(
        "ORD-0001",
        "2 L bench fermentation batch",
        245_000,
        clock.now_iso,
        metadata={"vessel": "bench_2L"},
    )

    clock.charge_foreground_compute(125.0)  # +2 min (floor(125/60); 5s remainder)
    clock.charge_agent_turn(used_tools=False)  # +10 min
    ledger.record_request()
    ledger.charge_compute_core_hours("JOB-0001", 2.5, clock.now_iso)
    ledger.charge_order("ORD-0002", "HPLC titer panel", 35_000, clock.now_iso)

    snap = ledger.statement(clock)
    assert isinstance(snap, LedgerSnapshot)
    assert snap.sim_time_iso == clock.now_iso
    assert snap.budget_total_cents == 9_600_000
    assert snap.budget_spent_cents == 280_000
    assert snap.budget_remaining_cents == 9_320_000
    assert snap.hours_allocated == pytest.approx(24.0)
    assert snap.hours_used == pytest.approx(17.0 / 60.0)
    assert snap.hours_remaining == pytest.approx(24.0 - 17.0 / 60.0)
    assert snap.compute_core_hours_allocated == pytest.approx(20.0)
    assert snap.compute_core_hours_used == pytest.approx(2.5)
    assert snap.compute_core_hours_remaining == pytest.approx(17.5)
    assert snap.requests_used == 2
    assert snap.request_allowance == 200

    assert len(snap.line_items) == 2
    first, second = snap.line_items
    assert first["order_id"] == "ORD-0001"
    assert first["sim_time_iso"] == "2031-05-01T09:05:00-05:00"
    assert first["description"] == "2 L bench fermentation batch"
    assert first["cost_cents"] == 245_000
    assert first["amount_dollars"] == "$2,450.00"
    assert first["balance_after_cents"] == 9_355_000
    assert first["balance_after_dollars"] == "$93,550.00"

    assert second["order_id"] == "ORD-0002"
    assert second["sim_time_iso"] == clock.now_iso
    assert second["description"] == "HPLC titer panel"
    assert second["cost_cents"] == 35_000
    assert second["amount_dollars"] == "$350.00"
    assert second["balance_after_cents"] == 9_320_000
    assert second["balance_after_dollars"] == "$93,200.00"

    # Line item text must never leak banned benchmark tokens.
    for item in snap.line_items:
        assert BANNED_TOKENS_RE.search(json.dumps(item)) is None


def test_snapshot_and_restore_round_trip_atomic() -> None:
    clock = _make_clock()
    ledger = ProjectLedger(
        budget_total_cents=500_000,
        compute_core_hours_allocated=8.0,
        request_allowance=50,
    )
    clock.charge_agent_turn(used_tools=True)
    ledger.record_request()
    ledger.charge_order("ORD-0001", "Media blank QC", 12_500, clock.now_iso, metadata={"lot": "L4"})
    ledger.charge_compute_core_hours("JOB-0001", 1.75, clock.now_iso)

    raw_json = json.dumps(ledger.snapshot_state())
    restored = ProjectLedger.from_snapshot(json.loads(raw_json))

    assert restored.statement(clock) == ledger.statement(clock)
    assert restored.compute_charges == ledger.compute_charges
    assert restored.requests_remaining == 49

    # Post-restore charges continue from exact remaining balances.
    clock.charge_agent_turn(used_tools=True)
    restored.charge_order("ORD-0002", "Pilot run", 487_500, clock.now_iso)
    assert restored.budget_remaining_cents == 0

    with pytest.raises(InsufficientFundsError):
        restored.charge_order("ORD-0003", "Over limit", 1, clock.now_iso)

    with pytest.raises(ComputeBudgetError):
        restored.charge_compute_core_hours("JOB-0002", 6.26, clock.now_iso)


def test_from_snapshot_rejects_corrupted_balances() -> None:
    bad_money = {
        "budget_total_cents": 1000,
        "budget_spent_cents": 1001,
        "compute_core_hours_allocated": 1.0,
        "compute_core_hours_used": 0.0,
        "request_allowance": 10,
        "requests_used": 0,
    }
    with pytest.raises(ValueError):
        ProjectLedger.from_snapshot(bad_money)

    bad_compute = {
        "budget_total_cents": 1000,
        "budget_spent_cents": 0,
        "compute_core_hours_allocated": 1.0,
        "compute_core_hours_used": 1.5,
        "request_allowance": 10,
        "requests_used": 0,
    }
    with pytest.raises(ValueError):
        ProjectLedger.from_snapshot(bad_compute)


def test_statement_accepts_clock_iso_string_and_none() -> None:
    ledger = ProjectLedger(
        budget_total_cents=250_000,
        compute_core_hours_allocated=6.0,
        request_allowance=40,
    )
    ts = "2031-05-01T10:15:00-05:00"
    ledger.charge_order("ORD-0001", "Probe assay", 10_000, ts)

    snap_str = ledger.statement(ts)
    assert isinstance(snap_str, LedgerSnapshot)
    assert snap_str.sim_time_iso == ts
    assert snap_str.hours_allocated == 0.0
    assert snap_str.hours_used == 0.0
    assert snap_str.hours_remaining == 0.0
    assert snap_str.budget_spent_cents == 10_000

    snap_none = ledger.statement(None)
    assert snap_none.sim_time_iso == ""
    assert snap_none.hours_allocated == 0.0
    assert snap_none.hours_used == 0.0
    assert snap_none.hours_remaining == 0.0

    clock = _make_clock()
    clock.charge_agent_turn(used_tools=True)
    bound_ledger = ProjectLedger(
        budget_total_cents=250_000,
        compute_core_hours_allocated=6.0,
        request_allowance=40,
        clock=clock,
    )
    bound_snap = bound_ledger.statement(ts)
    assert bound_snap.sim_time_iso == ts
    assert bound_snap.hours_allocated == pytest.approx(24.0)
    assert bound_snap.hours_used == pytest.approx(5.0 / 60.0)
    assert bound_snap.hours_remaining == pytest.approx(24.0 - 5.0 / 60.0)
    assert bound_ledger.statement().sim_time_iso == clock.now_iso


def test_project_ledger_injected_into_lab_service_get_ledger_statement() -> None:
    from workcell.lab_service import LabService
    from workcell.types import OrderRequest

    plugin = StubWorldPlugin()
    spec = plugin.tier_spec("L1")
    clock = _make_clock()
    ledger = ProjectLedger(
        budget_dollars=spec["budget_dollars"],
        compute_core_hours_allocated=float(spec["compute_core_hours"]),
        request_allowance=int(spec["request_allowance"]),
    )
    service = LabService(
        world_plugin=plugin,
        run_seed=101,
        tier_id="L1",
        clock=clock,
        ledger=ledger,
    )

    clock.charge_agent_turn(used_tools=True)  # +5 min
    ledger.record_request()
    ledger.charge_compute_core_hours("JOB-0001", 1.25, clock.now_iso)
    service.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.1}))

    stmt = service.get_ledger_statement()
    assert stmt["site_time_iso"] == clock.now_iso
    assert "sim_time_iso" not in stmt
    assert stmt["budget_spent_cents"] == 10_000
    assert stmt["budget_remaining_cents"] == 990_000
    assert stmt["hours_allocated"] == pytest.approx(24.0)
    assert stmt["hours_used"] == pytest.approx(10.0 / 60.0)
    assert stmt["hours_remaining"] == pytest.approx(24.0 - 10.0 / 60.0)
    assert stmt["compute_core_hours_allocated"] == pytest.approx(10.0)
    assert stmt["compute_core_hours_used"] == pytest.approx(1.25)
    assert stmt["compute_core_hours_remaining"] == pytest.approx(8.75)
    assert stmt["requests_used"] == 1
    assert len(stmt["line_items"]) == 1
