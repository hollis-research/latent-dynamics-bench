"""Tests for LabService per-order setup time, assay completion jitter, and scrubbed ledger/HTTP payloads."""

from __future__ import annotations

from datetime import datetime, time
import json
from typing import Any, Mapping

import pytest

from tests.workcell.stub_world import StubWorldPlugin
from workcell.client import EquipmentClient, EquipmentError
from workcell.clock import SimulatedClock
from workcell.lab_service import InMemoryLabLedger, LabHTTPServer, LabService
from workcell.ledger import ProjectLedger
from workcell.types import OrderRequest, OrderStatus


class _CultivationAndAssayStubPlugin(StubWorldPlugin):
    """Stub world providing cultivation, calibration, and business-day human assay orders."""

    def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
        return {
            **dict(super().equipment_catalogue(tier_id)),
            "micro_cultivation": {
                "price_cents": 12_000,
                "mode": "automated",
                "minutes": 60,
                "order_class": "experiment",
            },
            "bench_bioreactor": {
                "price_cents": 65_000,
                "mode": "automated",
                "minutes": 120,
                "order_class": "experiment",
            },
            "pilot_bioreactor": {
                "price_cents": 120_000,
                "mode": "automated",
                "minutes": 180,
                "order_class": "experiment",
            },
            "do_calibration": {"price_cents": 6_500, "mode": "automated", "minutes": 20},
        }

    def validate_order(
        self,
        world: Any,
        order: OrderRequest,
        lab_state: Mapping[str, Any],
        sim_now_iso: str,
    ) -> tuple[bool, str | None, int, int]:
        if order.order_type == "micro_cultivation":
            return True, None, 12_000, 60
        if order.order_type == "bench_bioreactor":
            return True, None, 65_000, 120
        if order.order_type == "pilot_bioreactor":
            return True, None, 120_000, 180
        if order.order_type == "do_calibration":
            return True, None, 6_500, 20
        return super().validate_order(world, order, lab_state, sim_now_iso)

    def simulate_order(
        self,
        world: Any,
        order: OrderRequest,
        noise_seed: int,
        lab_state: dict[str, Any],
        sim_now_iso: str,
        ready_at_iso: str,
    ) -> tuple[bool, Mapping[str, Any], str | None]:
        if order.order_type in {
            "micro_cultivation",
            "bench_bioreactor",
            "pilot_bioreactor",
            "do_calibration",
        }:
            return True, {"order_type": order.order_type, "completed_at_iso": ready_at_iso}, None
        return super().simulate_order(world, order, noise_seed, lab_state, sim_now_iso, ready_at_iso)


def _make_service(
    *,
    run_seed: int = 1003,
    start_iso: str = "2031-05-01T09:00:00-05:00",
    use_project_ledger: bool = False,
    charge_order_setup_time: bool = True,
    order_setup_minutes_cultivation: int | None = None,
    order_setup_minutes_assay: int | None = None,
) -> LabService:
    plugin = _CultivationAndAssayStubPlugin()
    spec = dict(plugin.tier_spec("L1"))
    spec["budget_dollars"] = 50_000.0
    clock = SimulatedClock(
        start_iso=start_iso,
        deadline_iso="2031-06-30T17:00:00-05:00",
        timezone=plugin.site_timezone,
        hours_allocated=24.0,
    )
    ledger: Any
    if use_project_ledger:
        ledger = ProjectLedger.from_tier_spec(spec)
        ledger.bind_clock(clock)
    else:
        ledger = InMemoryLabLedger.from_tier_spec(spec)
    return LabService(
        world_plugin=plugin,
        run_seed=run_seed,
        tier_id="L1",
        clock=clock,
        ledger=ledger,
        charge_order_setup_time=charge_order_setup_time,
        order_setup_minutes_cultivation=order_setup_minutes_cultivation,
        order_setup_minutes_assay=order_setup_minutes_assay,
    )


def test_per_order_setup_time_charged_for_direct_and_sdk_orders_only_on_accept() -> None:
    # Direct LabService.place_order path
    svc = _make_service(use_project_ledger=True)
    assert round(svc.clock.hours_used * 60) == 0

    # Cultivation orders charge 10 minutes each.
    r1 = svc.place_order(OrderRequest(order_type="micro_cultivation", payload={}, idempotency_key="k1"))
    assert round(svc.clock.hours_used * 60) == 10
    assert r1.placed_at_iso == "2031-05-01T09:10:00-05:00"
    assert r1.ready_at_iso == "2031-05-01T10:10:00-05:00"

    # Idempotent replay charges 0 minutes.
    r1_dup = svc.place_order(OrderRequest(order_type="micro_cultivation", payload={}, idempotency_key="k1"))
    assert r1_dup.order_id == r1.order_id
    assert round(svc.clock.hours_used * 60) == 10

    r2 = svc.place_order(OrderRequest(order_type="bench_bioreactor", payload={}))
    assert round(svc.clock.hours_used * 60) == 20
    assert r2.placed_at_iso == "2031-05-01T09:20:00-05:00"

    r3 = svc.place_order(OrderRequest(order_type="pilot_bioreactor", payload={}))
    assert round(svc.clock.hours_used * 60) == 30
    assert r3.placed_at_iso == "2031-05-01T09:30:00-05:00"

    # Calibration / assay orders charge 5 minutes each.
    r4 = svc.place_order(OrderRequest(order_type="do_calibration", payload={}))
    assert round(svc.clock.hours_used * 60) == 35
    r5 = svc.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0}))
    assert round(svc.clock.hours_used * 60) == 40

    # Status checks & validation charge 0 minutes.
    _ = svc.list_orders()
    _ = svc.get_order(r1.order_id)
    _ = svc.get_order_result(r1.order_id)
    _ = svc.get_ledger_statement()
    _ = svc.get_schedule_now()
    _ = svc.validate_plan({"x": 1.0, "u": 1.0})
    _ = svc.validate_predictions({"yield_a": [0.1, 0.2, 0.3, 0.4, 0.5], "yield_b": [0.1, 0.2, 0.3, 0.4, 0.5]})
    assert round(svc.clock.hours_used * 60) == 40

    # Rejected orders charge 0 minutes.
    ok, rec, err = svc.try_place_order(OrderRequest(order_type="unknown_type", payload={}))
    assert ok is False and rec is None and err is not None
    assert round(svc.clock.hours_used * 60) == 40

    # HTTP / aldervale Python SDK path charges the exact same setup times.
    with LabHTTPServer(svc) as server:
        with EquipmentClient(server.endpoint) as client:
            c_cult = client.orders.place("micro_cultivation", {})
            assert round(svc.clock.hours_used * 60) == 50
            assert c_cult["placed_at_iso"] == "2031-05-01T09:50:00-05:00"

            c_cal = client.orders.place("do_calibration", {})
            assert round(svc.clock.hours_used * 60) == 55
            assert c_cal["placed_at_iso"] == "2031-05-01T09:55:00-05:00"

            # SDK status checks & invalid order charge 0 minutes.
            _ = client.orders.list()
            _ = client.orders.get(c_cult["order_id"])
            _ = client.orders.result(c_cult["order_id"])
            _ = client.ledger.statement()
            _ = client.schedule.now()
            with pytest.raises(EquipmentError):
                client.orders.place("quick_probe", {"x": 99.0})
            assert round(svc.clock.hours_used * 60) == 55


def test_setup_time_configurable_and_preserved_across_snapshot_restore() -> None:
    plugin = _CultivationAndAssayStubPlugin()
    svc_off = _make_service(charge_order_setup_time=False)
    r_off = svc_off.place_order(OrderRequest(order_type="micro_cultivation", payload={}))
    assert round(svc_off.clock.hours_used * 60) == 0
    assert r_off.placed_at_iso == "2031-05-01T09:00:00-05:00"

    svc_custom = _make_service(
        order_setup_minutes_cultivation=12,
        order_setup_minutes_assay=7,
    )
    svc_custom.place_order(OrderRequest(order_type="micro_cultivation", payload={}))
    assert round(svc_custom.clock.hours_used * 60) == 12

    snap = json.loads(json.dumps(svc_custom.snapshot_state()))
    restored = LabService.from_snapshot(snap, world_plugin=plugin)
    restored.place_order(OrderRequest(order_type="do_calibration", payload={}))
    assert round(restored.clock.hours_used * 60) == 19


def test_business_day_assay_completion_jitter_is_deterministic_and_non_0800() -> None:
    # Placed on Saturday 2031-05-24 (before Memorial Day Monday 2031-05-26 holiday).
    # 2 business days from Tue 2031-05-27 -> Thu 2031-05-29, with jitter in [09:15, 16:45].
    svc_a = _make_service(run_seed=1003, start_iso="2031-05-24T10:00:00-05:00")
    svc_b = _make_service(run_seed=1003, start_iso="2031-05-24T10:00:00-05:00")
    svc_other_seed = _make_service(run_seed=2027, start_iso="2031-05-24T10:00:00-05:00")

    rec_a1 = svc_a.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0}))
    rec_a2 = svc_a.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.2, "u": 0.8}))
    rec_b1 = svc_b.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0}))
    rec_other = svc_other_seed.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0}))

    assert rec_a1.status == OrderStatus.QUEUED
    assert rec_a1.ready_at_iso == rec_b1.ready_at_iso
    assert rec_a1.ready_at_iso != rec_a2.ready_at_iso
    assert rec_a1.ready_at_iso != rec_other.ready_at_iso

    for rec in (rec_a1, rec_a2, rec_other):
        dt = datetime.fromisoformat(rec.ready_at_iso)
        assert dt.date().isoformat() == "2031-05-29"
        assert time(9, 15) <= dt.time() <= time(16, 45)
        assert dt.time() != time(8, 0)
        assert dt.second == 0


def test_http_and_ledger_payloads_scrub_sim_and_harness_field_names() -> None:
    banned_keys = (
        "sim_time_iso",
        "sim_now_iso",
        "draws_checked",
        "standing_decision",
        "standing_predictor",
        "core_hours_charged",
        "canonical_hash",
        "replicate_index",
        "cost_cents",
        "budget_total_cents",
        "budget_spent_cents",
        "budget_remaining_cents",
        "balance_after_cents",
        "price_cents",
    )
    for use_proj in (False, True):
        svc = _make_service(use_project_ledger=use_proj)
        with LabHTTPServer(svc) as server:
            with EquipmentClient(server.endpoint) as client:
                order = client.orders.place("micro_cultivation", {})
                client.schedule.wake_at("2031-05-01T12:00:00-05:00")
                payloads = [
                    client.health(),
                    client.vessels.list(),
                    client.vessels.catalogue(),
                    order,
                    client.orders.list(),
                    client.orders.get(order["order_id"]),
                    client.orders.result(order["order_id"]),
                    client.schedule.now(),
                    client.ledger.statement(),
                    client.submissions.validate_plan({"x": 1.1, "u": 1.0}),
                    client.submissions.submit_plan({"x": 1.1, "u": 1.0}),
                    client.submissions.status(),
                ]
                for item in payloads:
                    raw = json.dumps(item)
                    for key in banned_keys:
                        assert key not in raw, f"Banned key {key!r} exposed in HTTP payload: {raw}"
                assert "site_time_iso" in payloads[0]
                assert "site_time_iso" in payloads[7]
                assert "site_time_iso" in payloads[8]
                assert payloads[8]["line_items"][0]["timestamp_iso"]
                assert "site_time_iso" in payloads[11]


def test_bioreactor_l1_l2_l3_setup_time_parity_assay_jitter_and_zero_tells() -> None:
    from workcell.registry import list_registered_worlds, load_world

    if "bioreactor" not in list_registered_worlds():
        pytest.skip("bioreactor world plugin not installed (harness-only)")
    plugin = load_world("bioreactor")
    for tier_id in ("L1", "L2", "L3"):
        world = plugin.generate_world(1003, tier_id)
        spec = plugin.tier_spec(tier_id)
        clock = SimulatedClock(
            start_iso="2027-03-01T09:00:00-05:00",
            deadline_iso=str(spec["deadline_iso"]),
            timezone=plugin.site_timezone,
            hours_allocated=float(spec["hours_allocated"]),
        )
        svc = LabService(world_plugin=plugin, run_seed=1003, tier_id=tier_id, world=world, clock=clock)
        sop = dict(plugin.standard_recipe(world, tier_id).payload)
        micro_recipe = dict(sop)
        micro_recipe["o2_enrichment_pct"] = 21.0

        # Direct place_order: cultivation = 3 min, calibration = 1 min, invalid = 0 min.
        c1 = svc.place_order(OrderRequest(order_type="micro_cultivation", payload={"recipe": micro_recipe}))
        assert round(svc.clock.hours_used * 60) == 3
        cal1 = svc.place_order(OrderRequest(order_type="do_calibration", payload={"vessel_kind": "micro"}))
        assert round(svc.clock.hours_used * 60) == 4
        ok_bad, _, _ = svc.try_place_order(OrderRequest(order_type="micro_cultivation", payload={}))
        assert ok_bad is False
        assert round(svc.clock.hours_used * 60) == 4

        # SDK path parity: cultivation = 3 min, calibration/assay = 1 min, status/invalid = 0 min.
        with LabHTTPServer(svc) as server:
            with EquipmentClient(server.endpoint) as client:
                c2 = client.orders.place("bench_bioreactor", {"recipe": sop})
                assert round(svc.clock.hours_used * 60) == 7
                _ = client.orders.list()
                _ = client.ledger.statement()
                _ = client.schedule.now()
                assert round(svc.clock.hours_used * 60) == 7

                # Advance to bench completion and place a human assay to check workday jitter + 1 min setup.
                svc.clock.jump_to(c2["ready_at_iso"])
                bench_res = client.orders.result(c2["order_id"])
                if bench_res["status"] == "completed":
                    sid = bench_res["data"]["sample_id"]
                    assay_type = "dsp_recovery_assay" if tier_id == "L2" else ("plating_selective" if tier_id == "L3" else "hplc_assay")
                    a1 = client.orders.place(assay_type, {"sample_id": sid})
                    assert round(svc.clock.hours_used * 60) == 8
                    dt_a1 = datetime.fromisoformat(a1["ready_at_iso"])
                    assert time(9, 15) <= dt_a1.time() <= time(16, 45)
                    assert dt_a1.time() != time(8, 0)

                # Invalid SDK call charges 0 min and raises EquipmentError cleanly.
                with pytest.raises(EquipmentError):
                    client.orders.place("unknown_assay", {})
                assert round(svc.clock.hours_used * 60) == (8 if bench_res["status"] == "completed" else 7)
                assert cal1.order_id
                assert c1.order_id


def test_lab_service_midrun_cultivation_abort_delivers_at_failure_time_with_aliquots() -> None:
    from workcell.registry import list_registered_worlds, load_world

    if "bioreactor" not in list_registered_worlds():
        pytest.skip("bioreactor world plugin not installed (harness-only)")
    plugin = load_world("bioreactor")
    world = plugin.generate_world(1003, "L1")
    spec = plugin.tier_spec("L1")
    clock = SimulatedClock(
        start_iso="2027-03-01T09:00:00-05:00",
        deadline_iso=str(spec["deadline_iso"]),
        timezone=plugin.site_timezone,
        hours_allocated=float(spec["hours_allocated"]),
    )
    svc = LabService(world_plugin=plugin, run_seed=1003, tier_id="L1", world=world, clock=clock)
    sop = dict(plugin.standard_recipe(world, "L1").payload)
    harvest_h = float(sop["harvest_time_h"])

    # Find a run_seed that triggers the 5% mid-run loud failure deterministically.
    failing_rec = None
    svc = None
    clock = None
    for idx in range(300):
        c_try = SimulatedClock(
            start_iso="2027-03-01T09:00:00-05:00",
            deadline_iso=str(spec["deadline_iso"]),
            timezone=plugin.site_timezone,
            hours_allocated=float(spec["hours_allocated"]),
        )
        s_try = LabService(world_plugin=plugin, run_seed=1003 + idx, tier_id="L1", world=world, clock=c_try)
        rec = s_try.place_order(
            OrderRequest(
                order_type="bench_bioreactor",
                payload={"recipe": sop, "sample_times_h": [0.0, 2.0, 6.0, 12.0, 18.0, 24.0, harvest_h]},
            )
        )
        if rec.order_id in s_try._order_actual_ready:
            failing_rec = rec
            svc = s_try
            clock = c_try
            break

    assert failing_rec is not None and svc is not None and clock is not None
    scheduled_ready_iso = failing_rec.ready_at_iso
    actual_fail_iso = svc.effective_ready_at_iso(failing_rec.order_id)
    assert datetime.fromisoformat(actual_fail_iso) < datetime.fromisoformat(scheduled_ready_iso)

    # Before actual failure timestamp: strictly pending with scheduled ready_at_iso (zero leak).
    before_fail = svc.get_order_result(failing_rec.order_id)
    assert before_fail["status"] == "pending"
    assert before_fail["ready_at_iso"] == scheduled_ready_iso

    # At actual failure timestamp (strictly before scheduled harvest): returns failed with partial telemetry + aliquots!
    clock.jump_to(actual_fail_iso)
    failed = svc.get_order_result(failing_rec.order_id)
    assert failed["status"] == "failed"
    assert failed["ready_at_iso"] == actual_fail_iso
    assert failed["error"]
    data = failed["data"]
    assert 2.0 <= float(data["failure_time_h"]) < harvest_h
    assert data["failed_at_iso"] == actual_fail_iso
    assert len(data["online_timeseries"]) >= 1
    assert all(row["time_h"] <= data["failure_time_h"] + 1e-6 for row in data["online_timeseries"])
    assert len(data["aliquots"]) >= 1
    assert all(aq["time_h"] <= data["failure_time_h"] + 1e-6 for aq in data["aliquots"])

    # Retained aliquot from the aborted run can be assayed offline!
    first_aliquot_id = data["aliquots"][0]["sample_id"]
    assert first_aliquot_id.startswith(f"SMP-{failing_rec.order_id}-")
    assay_rec = svc.place_order(OrderRequest("dcw_assay", {"sample_id": first_aliquot_id}))
    clock.jump_to(assay_rec.ready_at_iso)
    assay_done = svc.get_order_result(assay_rec.order_id)
    assert assay_done["status"] in ("completed", "failed")
    if assay_done["status"] == "completed":
        assert assay_done["data"]["sample_id"] == first_aliquot_id
        assert len(assay_done["data"]["measurements"]) == 1
