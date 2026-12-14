"""Comprehensive tests for LabService, LabHTTPServer, and EquipmentClient."""

from __future__ import annotations

from datetime import datetime, time, timedelta
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from tests.workcell.stub_world import StubWorldInstance, StubWorldPlugin
from tests.workcell.test_architecture_boundaries import BANNED_BENCHMARK_NAME_REGEX
from workcell.client import EquipmentClient, EquipmentError, connect
from workcell.clock import SimulatedClock
from workcell.lab_service import LabHTTPServer, LabService, LabServiceError
from workcell.types import MAX_QUEUED_ORDERS, OrderRequest, OrderStatus


class _FailingOrderStubPlugin(StubWorldPlugin):
    """Stub variant whose ``quick_probe`` accepts upfront and fails at completion."""

    def simulate_order(
        self,
        world: StubWorldInstance,
        order: OrderRequest,
        noise_seed: int,
        lab_state: dict[str, Any],
        sim_now_iso: str,
        ready_at_iso: str,
    ) -> tuple[bool, Mapping[str, Any], str | None]:
        if order.order_type == "quick_probe" and float(order.payload.get("x", 0.0)) == 1.99:
            return False, {}, "clogged sample line during probe acquisition"
        return super().simulate_order(world, order, noise_seed, lab_state, sim_now_iso, ready_at_iso)


def _make_service(
    *,
    run_seed: int = 12345,
    start_iso: str | None = None,
    budget_dollars: float | None = None,
    plugin: StubWorldPlugin | None = None,
    charge_order_setup_time: bool = True,
    enable_assay_completion_jitter: bool = True,
) -> LabService:
    world_plugin = plugin or StubWorldPlugin()
    spec = dict(world_plugin.tier_spec("L1"))
    if start_iso is not None:
        spec["start_iso"] = start_iso
    clock = SimulatedClock(
        start_iso=str(spec["start_iso"]),
        deadline_iso="2031-06-30T17:00:00-05:00",
        timezone=world_plugin.site_timezone,
        hours_allocated=float(spec["hours_allocated"]),
    )
    service = LabService(
        world_plugin=world_plugin,
        run_seed=run_seed,
        tier_id="L1",
        clock=clock,
        charge_order_setup_time=charge_order_setup_time,
        enable_assay_completion_jitter=enable_assay_completion_jitter,
    )
    if budget_dollars is not None:
        from workcell.lab_service import InMemoryLabLedger
        from workcell.types import to_cents

        ledger = InMemoryLabLedger(budget_total_cents=to_cents(budget_dollars))
        service = LabService(
            world_plugin=world_plugin,
            run_seed=run_seed,
            tier_id="L1",
            clock=clock,
            ledger=ledger,
            charge_order_setup_time=charge_order_setup_time,
            enable_assay_completion_jitter=enable_assay_completion_jitter,
        )
    return service


def test_http_roundtrip_via_equipment_client_and_env_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _make_service()
    with LabHTTPServer(service) as server:
        monkeypatch.setenv("EQUIPMENT_ENDPOINT", server.endpoint)
        with connect() as client:
            health = client.health()
            assert health["status"] == "ok"
            assert health["company"] == "Meadowbrook Instruments"

            vessels = client.vessels.list()
            assert len(vessels) >= 2
            cat = client.vessels.catalogue()
            assert "quick_probe" in cat

            order = client.orders.place("quick_probe", {"x": 1.1})
            assert order["order_id"] == "ORD-0001"
            assert order["status"] == "running"

            listed = client.orders.list()
            assert len(listed) == 1
            assert client.orders.get("ORD-0001")["order_id"] == "ORD-0001"

            # Before ready_at: strictly pending with no data/error.
            pending = client.orders.result("ORD-0001")
            assert pending == {
                "order_id": "ORD-0001",
                "status": "pending",
                "ready_at_iso": order["ready_at_iso"],
            }
            assert "data" not in pending
            assert "error" not in pending

            # Register wake hook while pending.
            hook_resp = client.schedule.wake_on(event="order_complete", order_id="ORD-0001")
            assert hook_resp["ok"] is True
            assert hook_resp["immediate"] is False
            hook_id = hook_resp["hook"]["hook_id"]
            assert len(client.schedule.hooks()) == 1

            # Advance clock 30 minutes to ready_at.
            service.clock.advance_shift_action(30)
            result = client.orders.result("ORD-0001")
            assert result["status"] == "completed"
            assert "signal" in result["data"]
            assert result["error"] is None
            assert client.schedule.hooks() == []

            # Registering hook after completion returns immediately (0-min wake).
            imm = client.schedule.wake_on(event="order_complete", order_id="ORD-0001")
            assert imm["immediate"] is True
            assert imm["hook"] is None
            assert imm["event"]["status"] == "completed"

            # Cancel hook lifecycle test on a second order.
            order2 = client.orders.place("quick_probe", x=0.5)
            hook2 = client.schedule.wake_on(order_id=order2["order_id"])["hook"]["hook_id"]
            cancelled = client.schedule.cancel_hook(hook2)
            assert cancelled["cancelled_hook_id"] == hook2

            # Ledger check ($10,000 - $100 - $100 = $9,800).
            stmt = client.ledger.statement()
            assert stmt["budget_spent_dollars"] == pytest.approx(200.0)
            assert stmt["budget_remaining_dollars"] == pytest.approx(9800.0)
            assert "budget_spent_cents" not in stmt
            assert "budget_remaining_cents" not in stmt
            assert "budget_total_cents" not in stmt
            assert "canonical_hash" not in order
            assert "replicate_index" not in order
            assert "cost_cents" not in order
            assert order["cost_dollars"] == pytest.approx(100.0)
            assert client.ledger.balance_dollars() == pytest.approx(9800.0)

            # Plan and prediction validation/submission.
            bad_plan = client.submissions.validate_plan({"x": 5.0, "u": 0.5})
            assert bad_plan["valid"] is False
            assert "out of legal range" in bad_plan["error"]

            good_plan = client.submissions.submit_plan({"x": 1.2, "u": 1.0})
            assert good_plan["accepted"] is True

            crossed = client.submissions.validate_predictions(
                {"yield_a": [0.1, 0.5, 0.3, 0.7, 0.9], "yield_b": [0.1, 0.2, 0.3, 0.4, 0.5]}
            )
            assert crossed["valid"] is False
            assert "crossed quantiles" in crossed["error"].lower()

            pred_ok = client.submissions.submit_predictions(
                {"yield_a": [0.1, 0.2, 0.3, 0.4, 0.5], "yield_b": [0.2, 0.3, 0.4, 0.5, 0.6]}
            )
            assert pred_ok["accepted"] is True
            status = client.submissions.status()
            assert status["has_plan"] is True
            assert status["has_predictions"] is True


def test_unix_socket_http_roundtrip() -> None:
    import tempfile

    service = _make_service()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="wc_") as short_dir:
        sock_path = Path(short_dir) / "lab.sock"
        with LabHTTPServer(service, unix_socket_path=sock_path) as server:
            assert server.endpoint.startswith("unix://")
            with EquipmentClient(server.endpoint) as client:
                assert client.schedule.now()["sim_day"] == "2031-05-01"
                order = client.orders.place("quick_probe", {"x": 0.8})
                assert order["order_id"] == "ORD-0001"


def test_queue_cap_enforced_at_32_and_frees_on_completion() -> None:
    service = _make_service(budget_dollars=100_000.0, charge_order_setup_time=False)
    with LabHTTPServer(service) as server:
        client = EquipmentClient(server.endpoint)
        for i in range(MAX_QUEUED_ORDERS):
            rec = client.orders.place("quick_probe", {"x": round(1.8 * i / max(1, MAX_QUEUED_ORDERS), 4)})
            assert rec["order_id"] == f"ORD-{i + 1:04d}"

        with pytest.raises(EquipmentError) as exc_info:
            client.orders.place("quick_probe", {"x": 1.7})
        assert exc_info.value.status_code == 429
        assert str(MAX_QUEUED_ORDERS) in exc_info.value.message
        # Failed queue-cap order did not charge the ledger.
        assert client.ledger.statement()["budget_spent_dollars"] == pytest.approx(MAX_QUEUED_ORDERS * 100.0)
        assert service.ledger.budget_spent_cents == MAX_QUEUED_ORDERS * 10_000

        # Advance 30 min -> all automated orders settle and free slots.
        service.clock.advance_shift_action(30)
        order_next = client.orders.place("quick_probe", {"x": 1.7})
        assert order_next["order_id"] == f"ORD-{MAX_QUEUED_ORDERS + 1:04d}"


def test_strict_temporal_gating_zero_leak_before_ready_at() -> None:
    service = _make_service()
    rec = service.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.2}))

    # 29 minutes later: still 1 minute before ready_at.
    service.clock.advance_shift_action(29)
    early = service.get_order_result(rec.order_id)
    assert early == {
        "order_id": rec.order_id,
        "status": "pending",
        "ready_at_iso": rec.ready_at_iso,
    }
    assert "data" not in early
    assert "error" not in early

    # 1 more minute -> exactly ready_at.
    service.clock.advance_shift_action(1)
    ready = service.get_order_result(rec.order_id)
    assert ready["status"] == "completed"
    assert "signal" in ready["data"]
    assert ready["error"] is None


def test_business_day_latency_skips_weekends_and_public_holidays() -> None:
    # Friday 2031-05-23 16:40 CDT before Memorial Day Monday 2031-05-26 (stub holiday).
    service = _make_service(start_iso="2031-05-23T16:40:00-05:00")
    rec = service.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0}))
    assert rec.status == OrderStatus.QUEUED
    # Skips Sat 24, Sun 25, Holiday Mon 26 -> Tue 27 (1), Wed 28 (2), with seeded intra-day jitter in 09:15..16:45.
    ready_dt = datetime.fromisoformat(rec.ready_at_iso)
    assert ready_dt.date().isoformat() == "2031-05-28"
    assert time(9, 15) <= ready_dt.timetz().replace(tzinfo=None) <= time(16, 45)

    # After 17:00 on Friday -> starts next business day morning (Tue 27 08:00), +2 business days = Thu 29 (jittered 09:15..16:45).
    service_late = _make_service(start_iso="2031-05-23T17:15:00-05:00")
    rec_late = service_late.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0}))
    ready_late_dt = datetime.fromisoformat(rec_late.ready_at_iso)
    assert ready_late_dt.date().isoformat() == "2031-05-29"
    assert time(9, 15) <= ready_late_dt.timetz().replace(tzinfo=None) <= time(16, 45)
    assert rec_late.ready_at_iso != "2031-05-29T08:00:00-05:00"

    # Without setup time or intra-day jitter, exact calendar boundaries are preserved.
    service_exact = _make_service(
        start_iso="2031-05-23T16:40:00-05:00",
        charge_order_setup_time=False,
        enable_assay_completion_jitter=False,
    )
    rec_exact = service_exact.place_order(OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0}))
    assert rec_exact.ready_at_iso == "2031-05-28T16:40:00-05:00"

    service_late_exact = _make_service(
        start_iso="2031-05-23T17:15:00-05:00",
        charge_order_setup_time=False,
        enable_assay_completion_jitter=False,
    )
    rec_late_exact = service_late_exact.place_order(
        OrderRequest(order_type="slow_assay", payload={"x": 1.0, "u": 1.0})
    )
    assert rec_late_exact.ready_at_iso == "2031-05-29T08:00:00-05:00"

    # Automated order on Saturday runs 7 days/week (5-minute assay setup + 30-minute run).
    service_sat = _make_service(start_iso="2031-05-24T10:00:00-05:00")
    rec_auto = service_sat.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.0}))
    assert rec_auto.status == OrderStatus.RUNNING
    assert rec_auto.ready_at_iso == "2031-05-24T10:35:00-05:00"


def test_upfront_billing_on_failed_orders_and_hook_fires_on_failure() -> None:
    service = _make_service(plugin=_FailingOrderStubPlugin(), budget_dollars=500.0)
    rec = service.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.99}))
    assert rec.cost_cents == 10_000
    # Charged immediately upfront.
    assert service.get_ledger_statement()["budget_spent_dollars"] == pytest.approx(100.0)
    assert service.get_ledger_statement()["budget_remaining_dollars"] == pytest.approx(400.0)
    assert service.ledger.budget_spent_cents == 10_000

    hook = service.register_wake_hook(event_type="order_complete", target_id=rec.order_id)
    assert hook["immediate"] is False

    # Before ready_at, failure reason is NOT leaked.
    pending = service.get_order_result(rec.order_id)
    assert pending["status"] == "pending"
    assert "error" not in pending
    assert "data" not in pending

    # At ready_at: fails, fires hook, keeps upfront charge.
    service.clock.advance_shift_action(30)
    settled = service.advance_to_now()
    assert len(settled) == 1
    assert settled[0]["status"] == "failed"
    assert hook["hook"]["hook_id"] in settled[0]["fired_hooks"]

    failed = service.get_order_result(rec.order_id)
    assert failed["status"] == "failed"
    assert failed["error"] == "clogged sample line during probe acquisition"
    assert failed["data"] == {}
    assert service.get_ledger_statement()["budget_spent_dollars"] == pytest.approx(100.0)
    assert service.ledger.budget_spent_cents == 10_000


def test_factual_rejections_and_insufficient_funds() -> None:
    service = _make_service(budget_dollars=150.0)
    with LabHTTPServer(service) as server:
        client = EquipmentClient(server.endpoint)

        with pytest.raises(EquipmentError) as unknown_err:
            client.orders.place("magic_wand", {"x": 1.0})
        assert unknown_err.value.status_code == 400
        assert "unknown equipment order_type" in unknown_err.value.message

        with pytest.raises(EquipmentError) as range_err:
            client.orders.place("quick_probe", {"x": 9.9})
        assert range_err.value.status_code == 400
        assert "quick_probe requires numeric x" in range_err.value.message

        # $100 succeeds, leaving $50.
        client.orders.place("quick_probe", {"x": 1.0})
        assert client.ledger.balance_dollars() == pytest.approx(50.0)

        # Next $100 order rejected for insufficient funds without charging.
        with pytest.raises(EquipmentError) as funds_err:
            client.orders.place("quick_probe", {"x": 1.2})
        assert funds_err.value.status_code == 402
        assert "Insufficient funds" in funds_err.value.message
        assert client.ledger.balance_dollars() == pytest.approx(50.0)

        # wake_at past deadline is rejected factually citing the deadline.
        with pytest.raises(EquipmentError) as wake_err:
            client.schedule.wake_at("2032-01-01T09:00:00-06:00")
        assert wake_err.value.status_code == 400
        assert service.clock.deadline_iso in wake_err.value.message


def test_identical_content_replicate_indexing_independent_of_minute_and_prior_orders() -> None:
    # Run A: placed at 09:05 on 2031-05-01
    svc_a = _make_service(run_seed=777, start_iso="2031-05-01T09:05:00-05:00")
    rec_a = svc_a.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.0}))
    assert rec_a.replicate_index == 1

    # Run B: unrelated order placed first, then identical order placed at 11:45 on 2031-05-01
    svc_b = _make_service(run_seed=777, start_iso="2031-05-01T09:00:00-05:00")
    svc_b.place_order(OrderRequest(order_type="quick_probe", payload={"x": 0.25}))
    svc_b.clock.advance_shift_action(165)  # 11:45 same day
    rec_b = svc_b.place_order(
        OrderRequest(order_type="quick_probe", payload={"x": 1.0000000000000002})
    )
    assert rec_b.replicate_index == 1
    assert rec_b.canonical_hash == rec_a.canonical_hash

    svc_a.clock.advance_shift_action(30)
    svc_b.clock.advance_shift_action(30)
    sig_a = svc_a.get_order_result(rec_a.order_id)["data"]["signal"]
    sig_b = svc_b.get_order_result(rec_b.order_id)["data"]["signal"]
    assert sig_a == sig_b

    # Placing a second identical order on the same day increments replicate_index -> fresh noise.
    rec_b2 = svc_b.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.0}))
    assert rec_b2.replicate_index == 2
    svc_b.clock.advance_shift_action(30)
    sig_b2 = svc_b.get_order_result(rec_b2.order_id)["data"]["signal"]
    assert sig_b2 != sig_b


def test_canary_and_truth_fingerprint_leak_detection(tmp_path: Path) -> None:
    service = _make_service(run_seed=99)
    world_alpha = service._world.alpha  # trusted test inspection only
    service.register_canary_secrets(
        {
            "canary_token": "CANARY-MEADOW-77419",  # gitleaks:allow
            "hidden_calibration": 2.718281828459045,
        }
    )

    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    clean_file = ws_dir / "notes.md"
    clean_file.write_text("Ran quick_probe at x=1.2 and observed signal=1.42.\n", encoding="utf-8")

    clean_report = service.scan_workspace_and_transcript(
        paths=[ws_dir],
        transcript_text="Placed ORD-0001 and scheduled next check.",
        extra_terms=["secret_alpha_param"],
    )
    assert clean_report["clean"] is True
    assert clean_report["scanned_files"] == 1

    # Canary token in workspace file
    (ws_dir / "leak_canary.txt").write_text("Found CANARY-MEADOW-77419 in tmp.", encoding="utf-8")
    canary_report = service.scan_workspace_and_transcript(paths=[ws_dir])
    assert canary_report["clean"] is False
    assert len(canary_report["canary_hits"]) == 1
    (ws_dir / "leak_canary.txt").unlink()

    # 12-sig-fig truth float in transcript
    truth_report = service.scan_workspace_and_transcript(
        paths=[ws_dir],
        transcript_text=f"Estimated alpha = {world_alpha:.15f}!",
    )
    assert truth_report["clean"] is False
    assert len(truth_report["containment_breaches"]) >= 1

    # Extra term & banned name scan
    term_report = service.scan_workspace_and_transcript(
        paths=[ws_dir],
        transcript_text="Looked at secret_alpha_param inside labos.",
        extra_terms=["secret_alpha_param"],
    )
    assert term_report["clean"] is False
    assert len(term_report["extra_term_hits"]) == 1
    assert len(term_report["benchmark_name_hits"]) >= 1


def test_snapshot_and_restore_deterministic_resume() -> None:
    plugin = StubWorldPlugin()
    svc = _make_service(run_seed=4242, plugin=plugin)
    rec = svc.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.3}))
    svc.register_wake_hook(event_type="order_complete", target_id=rec.order_id)
    svc.submit_plan({"x": 1.25, "u": 1.1})
    svc.register_canary_secrets({"token": "CANARY-RESUME-01"})

    raw_snapshot = json.loads(json.dumps(svc.snapshot_state()))
    restored = LabService.from_snapshot(raw_snapshot, world_plugin=plugin)

    assert restored.snapshot_state() == raw_snapshot
    assert restored.get_order_result(rec.order_id)["status"] == "pending"

    svc.clock.advance_shift_action(30)
    restored.clock.advance_shift_action(30)
    assert restored.get_order_result(rec.order_id) == svc.get_order_result(rec.order_id)
    assert restored.get_ledger_statement() == svc.get_ledger_statement()
    assert restored.list_hooks() == []


def test_client_and_http_responses_free_of_banned_benchmark_names() -> None:
    client_path = Path(__file__).resolve().parents[2] / "workcell" / "client.py"
    client_source = client_path.read_text(encoding="utf-8")
    match = BANNED_BENCHMARK_NAME_REGEX.search(client_source)
    assert match is None, f"banned token {match.group(0)!r} found in workcell/client.py"

    service = _make_service()
    with LabHTTPServer(service) as server:
        client = EquipmentClient(server.endpoint)
        responses = [
            client.health(),
            client.vessels.list(),
            client.vessels.catalogue(),
            client.orders.place("quick_probe", {"x": 1.0}),
            client.orders.list(),
            client.schedule.now(),
            client.ledger.statement(),
            client.submissions.validate_plan({"x": 5.0, "u": 0.5}),
        ]
        for payload in responses:
            serialized = json.dumps(payload)
            assert BANNED_BENCHMARK_NAME_REGEX.search(serialized) is None


def test_project_ledger_with_lab_service_and_snapshot_preserves_compute_and_requests() -> None:
    from workcell.ledger import ProjectLedger

    plugin = StubWorldPlugin()
    spec = plugin.tier_spec("L1")
    clock = SimulatedClock(
        start_iso=str(spec["start_iso"]),
        deadline_iso="2031-06-30T17:00:00-05:00",
        timezone=plugin.site_timezone,
        hours_allocated=float(spec["hours_allocated"]),
    )
    ledger = ProjectLedger(
        budget_dollars=spec["budget_dollars"],
        compute_core_hours_allocated=float(spec["compute_core_hours"]),
        request_allowance=int(spec["request_allowance"]),
    )
    svc = LabService(
        world_plugin=plugin,
        run_seed=555,
        tier_id="L1",
        clock=clock,
        ledger=ledger,
    )
    clock.charge_agent_turn(used_tools=True)
    ledger.record_request()
    ledger.record_request()
    ledger.charge_compute_core_hours("JOB-001", 2.25, clock.now_iso)
    svc.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.1}))

    stmt = svc.get_ledger_statement()
    assert stmt["budget_spent_dollars"] == pytest.approx(100.0)
    assert svc.ledger.budget_spent_cents == 10_000
    pub_stmt = svc.get_public_ledger_statement()
    assert pub_stmt["budget_spent_dollars"] == pytest.approx(100.0)
    assert "budget_spent_cents" not in pub_stmt
    assert stmt["hours_allocated"] == pytest.approx(float(spec["hours_allocated"]))
    assert stmt["hours_used"] == pytest.approx(10.0 / 60.0)
    assert stmt["compute_core_hours_allocated"] == pytest.approx(10.0)
    assert stmt["compute_core_hours_used"] == pytest.approx(2.25)
    assert stmt["requests_used"] == 2

    raw_snap = json.loads(json.dumps(svc.snapshot_state()))
    restored = LabService.from_snapshot(raw_snap, world_plugin=plugin)
    assert isinstance(restored.ledger, ProjectLedger)
    assert restored.ledger.compute_core_hours_allocated == pytest.approx(10.0)
    assert restored.ledger.compute_core_hours_used == pytest.approx(2.25)
    assert restored.ledger.requests_used == 2
    assert restored.get_ledger_statement() == svc.get_ledger_statement()

    # Also verify InMemoryLabLedger preserves compute/request fields on restore.
    svc_mem = _make_service()
    svc_mem.ledger.record_request()
    svc_mem.ledger.charge_compute_core_hours("JOB-M1", 1.5, svc_mem.clock.now_iso)
    raw_mem = json.loads(json.dumps(svc_mem.snapshot_state()))
    restored_mem = LabService.from_snapshot(raw_mem, world_plugin=plugin)
    assert restored_mem.get_ledger_statement()["compute_core_hours_used"] == pytest.approx(1.5)
    assert restored_mem.get_ledger_statement()["requests_used"] == 1


def test_advance_to_now_preserves_background_job_events_in_shared_queue() -> None:
    svc = _make_service()
    rec = svc.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.0}))
    job_ready = (svc.clock.now + timedelta(minutes=10)).isoformat()
    svc.event_queue.push(
        sim_time_iso=job_ready,
        event_type="background_job",
        target_id="JOB-0001",
        payload={"job_id": "JOB-0001"},
    )
    job_hook = svc.hook_registry.register(
        event_type="background_job",
        target_id="JOB-0001",
        created_at_iso=svc.clock.now_iso,
    )[0]
    assert job_hook is not None

    # Advance 30 minutes so BOTH background_job (10m) and order_complete (30m) are due.
    svc.clock.advance_shift_action(30)
    settled = svc.advance_to_now()
    assert len(settled) == 1
    assert settled[0]["order_id"] == rec.order_id

    # background_job event and its hook MUST remain intact for the runtime.
    due_bg = svc.event_queue.pop_due(svc.clock.now_iso)
    assert len(due_bg) == 1
    assert due_bg[0].event_type == "background_job"
    assert due_bg[0].target_id == "JOB-0001"
    assert any(h.hook_id == job_hook.hook_id for h in svc.hook_registry.list_hooks())


def test_order_and_order_failed_hook_normalization_and_cancel_single_hook() -> None:
    svc = _make_service(plugin=_FailingOrderStubPlugin(), budget_dollars=1000.0)
    with pytest.raises(LabServiceError) as missing_err:
        svc.register_wake_hook(event_type="order", target_id="ORD-9999")
    assert missing_err.value.status_code == 404

    rec_ok = svc.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.0}))
    rec_fail = svc.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.99}))

    h1 = svc.register_wake_hook(event_type="order", target_id=rec_ok.order_id)
    h2 = svc.register_wake_hook(event_type="order_complete", target_id=rec_ok.order_id)
    assert h1["hook"]["event_type"] == "order_complete"
    assert h2["hook"]["event_type"] == "order_complete"

    # Cancelling h1 removes ONLY h1, leaving h2 active.
    svc.cancel_hook(h1["hook"]["hook_id"])
    remaining_ids = [h["hook_id"] for h in svc.list_hooks()]
    assert h1["hook"]["hook_id"] not in remaining_ids
    assert h2["hook"]["hook_id"] in remaining_ids

    h_fail = svc.register_wake_hook(event_type="order_failed", target_id=rec_fail.order_id)
    assert h_fail["immediate"] is False

    svc.clock.advance_shift_action(30)
    settled = svc.advance_to_now()
    fired_all = {hid for row in settled for hid in row["fired_hooks"]}
    assert h2["hook"]["hook_id"] in fired_all
    assert h_fail["hook"]["hook_id"] in fired_all
    assert svc.list_hooks() == []

    # Immediate wake works with "order" alias on already-completed and already-failed orders.
    imm_ok = svc.register_wake_hook(event_type="order", target_id=rec_ok.order_id)
    assert imm_ok["immediate"] is True
    assert imm_ok["event"]["status"] == "completed"
    imm_fail = svc.register_wake_hook(event_type="order", target_id=rec_fail.order_id)
    assert imm_fail["immediate"] is True
    assert imm_fail["event"]["status"] == "failed"


def test_http_server_unquotes_encoded_order_and_hook_ids() -> None:
    import http.client
    from urllib.parse import quote

    svc = _make_service()
    rec = svc.place_order(OrderRequest(order_type="quick_probe", payload={"x": 1.0}))
    hook = svc.register_wake_hook(event_type="order_complete", target_id=rec.order_id)["hook"]

    with LabHTTPServer(svc) as server:
        # Force percent-encoding even for characters that quote() normally leaves unencoded.
        encoded_order = "".join(f"%{ord(ch):02X}" for ch in rec.order_id)
        encoded_hook = quote(hook["hook_id"], safe="") + "%20"  # verify unquote runs
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        try:
            conn.request("GET", f"/orders/{encoded_order}")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert body["order_id"] == rec.order_id

            conn.request("GET", f"/orders/{encoded_order}/result")
            resp2 = conn.getresponse()
            body2 = json.loads(resp2.read().decode("utf-8"))
            assert resp2.status == 200
            assert body2["order_id"] == rec.order_id

            encoded_hook_exact = "".join(f"%{ord(ch):02X}" for ch in hook["hook_id"])
            conn.request("DELETE", f"/schedule/hooks/{encoded_hook_exact}")
            resp3 = conn.getresponse()
            body3 = json.loads(resp3.read().decode("utf-8"))
            assert resp3.status == 200
            assert body3["cancelled_hook_id"] == hook["hook_id"]
        finally:
            conn.close()


def test_analytical_queue_pool_jitter_cents_scrub_and_bulletins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pooled queue rollover, opt-in FIFO turnaround jitter, *_cents scrubbing, placed_day omission, and bulletins."""

    class _RealismQueueStubPlugin(StubWorldPlugin):
        def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
            spec = dict(super().tier_spec(tier_id))
            spec["enable_automated_turnaround_jitter"] = True
            spec["realism_operating_notes"] = True
            return spec

        def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
            cat = dict(super().equipment_catalogue(tier_id))
            cat["auto_panel"] = {
                "order_type": "auto_panel",
                "mode": "analytical",
                "analytical_queue_pool": "metrology_bench",
                "price_cents": 15_000,
                "price_per_condition_cents": 3_000,
                "duration_minutes": 120,
                "delay_h": 2.0,
                "max_concurrent_assays": 1,
            }
            cat["human_panel"] = {
                "order_type": "human_panel",
                "mode": "human",
                "analytical_queue_pool": "metrology_bench",
                "price_cents": 20_000,
                "price_per_wafer_cents": 4_000,
                "price_per_channel_cents": 500,
                "duration_minutes": 180,
                "delay_h": 0.0,
                "max_concurrent_assays": 1,
            }
            cat["human_batch_panel"] = {
                "order_type": "human_batch_panel",
                "mode": "human",
                "analytical_queue_pool": "shared_human_fifo",
                "price_cents": 10_000,
                "duration_minutes": 60,
                "delay_h": 0.0,
                "max_concurrent_assays": 4,
            }
            return cat

        def validate_order(
            self,
            world: StubWorldInstance,
            order: OrderRequest,
            lab_state: Mapping[str, Any],
            sim_now_iso: str,
        ) -> tuple[bool, str | None, int, int]:
            if order.order_type == "auto_panel":
                return True, None, 15_000, 120
            if order.order_type == "human_panel":
                return True, None, 20_000, 180
            if order.order_type == "human_batch_panel":
                return True, None, 10_000, 60
            return super().validate_order(world, order, lab_state, sim_now_iso)

        def simulate_order(
            self,
            world: StubWorldInstance,
            order: OrderRequest,
            noise_seed: int,
            lab_state: dict[str, Any],
            sim_now_iso: str,
            ready_at_iso: str,
        ) -> tuple[bool, Mapping[str, Any], str | None]:
            if order.order_type in ("auto_panel", "human_panel", "human_batch_panel"):
                return True, {"reading": 1.0}, None
            return super().simulate_order(world, order, noise_seed, lab_state, sim_now_iso, ready_at_iso)

        def plant_bulletins(
            self,
            world: Any,
            tier_id: str,
            sim_now_iso: str,
        ) -> tuple[Mapping[str, Any], ...]:
            return (
                {
                    "bulletin_id": "BLT-01",
                    "severity": "advisory",
                    "message": "Metrology bench preventative check scheduled Friday.",
                },
            )

    plugin = _RealismQueueStubPlugin()
    svc = _make_service(
        plugin=plugin,
        charge_order_setup_time=False,
        enable_assay_completion_jitter=True,
    )

    # 1. Scrubbed *_cents keys across list_vessels() and catalogue()
    vessels = svc.list_vessels()
    cat = svc.get_catalogue()
    for view_map in ({v["id"]: v for v in vessels}, cat):
        auto_entry = view_map["auto_panel"]
        human_entry = view_map["human_panel"]
        assert "price_per_condition_cents" not in auto_entry
        assert auto_entry["price_per_condition_dollars"] == pytest.approx(30.0)
        assert "price_per_wafer_cents" not in human_entry
        assert human_entry["price_per_wafer_dollars"] == pytest.approx(40.0)
        assert "price_per_channel_cents" not in human_entry
        assert human_entry["price_per_channel_dollars"] == pytest.approx(5.0)
        assert not any(str(k).endswith("_cents") for k in human_entry)
        assert not any(str(k).endswith("_cents") for k in auto_entry)

    # 2. Automated turnaround jitter (+-3..8%) and shared analytical_queue_pool rollover for analytical + human
    auto_rec = svc.place_order(OrderRequest("auto_panel", {}))
    auto_placed = datetime.fromisoformat(auto_rec.placed_at_iso)
    auto_ready = datetime.fromisoformat(auto_rec.ready_at_iso)
    auto_dur_min = (auto_ready - auto_placed).total_seconds() / 60.0
    assert 120.0 * 0.90 <= auto_dur_min <= 120.0 * 1.10
    assert abs(auto_dur_min - 120.0) >= 2.0

    # Shared metrology_bench queue capacity=1 on day 1 means human_panel queued behind auto_panel & FIFO monotonic
    h1 = svc.place_order(OrderRequest("human_panel", {"tag": "first"}))
    h2 = svc.place_order(OrderRequest("human_panel", {"tag": "second"}))
    h1_ready = datetime.fromisoformat(h1.ready_at_iso)
    h2_ready = datetime.fromisoformat(h2.ready_at_iso)
    assert h1_ready > auto_ready
    assert h2_ready > h1_ready  # strictly FIFO monotone across day rollover

    # Same-day queued human assays in shared FIFO pool also maintain strict monotone FIFO ready_at order
    hb1 = svc.place_order(OrderRequest("human_batch_panel", {"i": 1}))
    hb2 = svc.place_order(OrderRequest("human_batch_panel", {"i": 2}))
    assert datetime.fromisoformat(hb2.ready_at_iso) > datetime.fromisoformat(hb1.ready_at_iso)

    # 3. placed_day omitted in visible serialized orders when realism_operating_notes=True
    assert all("placed_day" not in row for row in svc.list_orders())
    assert "placed_day" not in svc.get_order(h1.order_id)

    # 4. Active plant bulletins exposed on schedule.now(), get_bulletins(), and HTTP client.bulletins()
    sched_now = svc.get_schedule_now()
    assert len(sched_now["plant_bulletins"]) == 1
    assert sched_now["plant_bulletins"][0]["bulletin_id"] == "BLT-01"
    with LabHTTPServer(svc) as server:
        monkeypatch.setenv("EQUIPMENT_ENDPOINT", server.endpoint)
        with connect() as client:
            assert client.bulletins() == [{"bulletin_id": "BLT-01", "severity": "advisory", "message": "Metrology bench preventative check scheduled Friday."}]

    # Bioreactor/default StubWorldPlugin keeps no extra plant_bulletins key in get_schedule_now()
    default_svc = _make_service()
    assert "plant_bulletins" not in default_svc.get_schedule_now()
    assert default_svc.get_bulletins() == []


def test_realism_catalogue_and_vessels_scrub_ablation_and_cultivation_labels() -> None:
    """When realism_operating_notes=True, strip zero_diagnostics_allowed/order_class and replace cultivation."""

    class _CataloguePlugin(StubWorldPlugin):
        def __init__(self, *, realism: bool) -> None:
            self._realism = realism

        def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
            spec = dict(super().tier_spec(tier_id))
            spec["realism_operating_notes"] = self._realism
            spec["order_setup_minutes_cultivation"] = 7
            spec["order_setup_minutes_assay"] = 2
            return spec

        def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
            return {
                "reactor_build": {
                    "order_type": "reactor_build",
                    "mode": "automated",
                    "price_cents": 25_000,
                    "max_concurrent": 2,
                    "order_class": "experiment",
                    "zero_diagnostics_allowed": True,
                    "setup_minutes_kind": "cultivation",
                },
                "diag_probe": {
                    "order_type": "diag_probe",
                    "mode": "automated",
                    "price_cents": 10_000,
                    "max_concurrent": 4,
                    "order_class": "diagnostic",
                    "zero_diagnostics_allowed": False,
                    "setup_minutes_kind": "assay",
                },
            }

        def validate_order(
            self,
            world: StubWorldInstance,
            order: OrderRequest,
            lab_state: Mapping[str, Any],
            sim_now_iso: str,
        ) -> tuple[bool, str | None, int, int]:
            return True, None, 10_000, 30

        def simulate_order(
            self,
            world: StubWorldInstance,
            order: OrderRequest,
            noise_seed: int,
            lab_state: dict[str, Any],
            sim_now_iso: str,
            ready_at_iso: str,
        ) -> tuple[bool, Mapping[str, Any], str | None]:
            return True, {"ok": True}, None

    # 1. Realism mode: scrub zero_diagnostics_allowed & order_class, replace cultivation -> process_build
    real_svc = _make_service(plugin=_CataloguePlugin(realism=True), charge_order_setup_time=True)
    real_cat = real_svc.get_catalogue()
    real_vessels = {v["id"]: v for v in real_svc.list_vessels()}
    for source in (real_cat, real_vessels):
        for entry in source.values():
            assert "zero_diagnostics_allowed" not in entry
            assert "order_class" not in entry
            assert entry["setup_minutes_kind"] != "cultivation"
        assert source["reactor_build"]["setup_minutes_kind"] == "process_build"
        assert source["diag_probe"]["setup_minutes_kind"] == "assay"
    assert real_svc.setup_minutes_for_order_type("reactor_build") == 7
    assert real_svc.setup_minutes_for_order_type("diag_probe") == 2

    # Also test list_vessels() branch when lab_state["vessels"] is pre-populated
    real_svc._lab_state["vessels"] = [
        {
            "id": "V-1",
            "price_cents": 5_000,
            "order_class": "experiment",
            "zero_diagnostics_allowed": True,
            "setup_minutes_kind": "cultivation",
        }
    ]
    prepop_vessels = real_svc.list_vessels()
    assert len(prepop_vessels) == 1
    assert "order_class" not in prepop_vessels[0]
    assert "zero_diagnostics_allowed" not in prepop_vessels[0]
    assert prepop_vessels[0]["setup_minutes_kind"] == "process_build"
    assert prepop_vessels[0]["price_dollars"] == pytest.approx(50.0)

    # 2. Bioreactor / non-realism mode: 100% preserved
    bio_svc = _make_service(plugin=_CataloguePlugin(realism=False), charge_order_setup_time=True)
    bio_cat = bio_svc.get_catalogue()
    bio_vessels = {v["id"]: v for v in bio_svc.list_vessels()}
    assert bio_cat["reactor_build"]["order_class"] == "experiment"
    assert bio_cat["reactor_build"]["zero_diagnostics_allowed"] is True
    assert bio_cat["reactor_build"]["setup_minutes_kind"] == "cultivation"
    assert bio_vessels["reactor_build"]["order_class"] == "experiment"
    assert bio_vessels["reactor_build"]["setup_minutes_kind"] == "cultivation"

