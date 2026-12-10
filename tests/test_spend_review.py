import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from organon.labos.openrouter import HTTPResponse, OpenRouterClient, OpenRouterSettings
from organon.labos.phase_spend import PhaseSpend, PhaseSpendError
from organon.labos.spend_review import SpendReview


MODEL = "lab/model"
PIN = "host/fp8"


@pytest.fixture
def policy(tmp_path):
    (tmp_path / "catalog.json").write_text(json.dumps({"data": {"id": MODEL, "endpoints": [{
        "tag": PIN, "provider_name": "Host", "context_length": 1000,
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
    }]}}))
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"ledger": "phase.sqlite3", "limit_usd": "0.0015",
                               "routes": {MODEL: {"pin": PIN, "catalog": "catalog.json"}}}))
    return path


def attach(phase, policy, *, draw="draw-a", threshold="0.001", program="100", cohort=(), snapshot=None):
    gate = SpendReview(phase, draw_id=draw, draw_threshold_usd=threshold,
                       program_threshold_usd=program, cohort_attempt_ids=cohort,
                       artifact_dir=policy.parent / "trusted-review", poll_seconds=0.005,
                       snapshot=snapshot)
    phase.spend_review = gate
    return gate


def pending(gate, count=1, *, wait_started=False):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        report = gate.report()
        rows = [r for r in report["reviews"] if r["approved"] is None]
        waiting = any(row["ended"] is None for row in report["pauses"])
        if len(rows) == count and (waiting or not wait_started):
            return rows
        time.sleep(0.005)
    raise AssertionError("review did not become pending")


def approve(gate, review):
    return gate.approve(review["id"], operator="test operator", reason="inspected spend and trace",
                        approval_key=gate.key_path.read_text())


def test_crossing_waits_then_doubles_without_dollar_refusal(policy):
    phase = PhaseSpend(str(policy))
    gate = attach(phase, policy)
    phase.draw_limit, phase.funded_limit = (0, 1), 1
    first = phase.reserve(MODEL, 1_100_000)
    phase.settle(first, "0.0011", "one")
    assert phase.draw_billed_nanos() == 1_100_000
    with ThreadPoolExecutor() as pool:
        future = pool.submit(phase.reserve, MODEL, 1_100_000)
        # Reservation one can publish the pending review before reservation
        # two begins waiting. Approve only after testing the actual pause.
        review = pending(gate, wait_started=True)[0]
        assert not future.done()
        assert approve(gate, review) == 2_000_000
        second = future.result(timeout=3)
    assert second > first  # Phase cap and draw guard pause only; they do not stop runs.
    assert gate.pause_seconds > 0
    assert gate.report()["pauses"][0]["duration"] > 0
    restarted = attach(PhaseSpend(str(policy)), policy)
    assert restarted.report()["reviews"][0]["next_threshold"] == 2_000_000


def test_program_threshold_serializes_concurrent_draws_and_excludes_prior(policy):
    phase = PhaseSpend(str(policy))
    prior = phase.reserve(MODEL, 1_200_000)
    phase.settle(prior, "0.0012", "prior")
    a = attach(phase, policy, threshold="1", program="0.001")
    bphase = PhaseSpend(str(policy))
    b = attach(bphase, policy, draw="draw-b", threshold="1", program="0.001")
    first = phase.reserve(MODEL, 1_100_000)  # Prior $0.0012 is excluded.
    with ThreadPoolExecutor() as pool:
        future = pool.submit(bphase.reserve, MODEL, 100)
        review = pending(b)[0]
        assert review["scope"] == "program"
        assert review["used"] == 1_100_000  # Includes the other draw's live reservation.
        assert not future.done()
        assert len(a.report()["reviews"]) == 1
        phase.settle(first, "0.0005", "a")
        time.sleep(0.02)
        assert not future.done()  # A later lower receipt is not operator approval.
        approve(a, review)
        future.result(timeout=3)


def test_frozen_cohort_counts_only_explicit_ids_and_rejects_drift(policy):
    phase = PhaseSpend(str(policy))
    one = phase.reserve(MODEL, 500_000)
    phase.settle(one, "0.0005", "one")
    two = phase.reserve(MODEL, 500_000)
    phase.settle(two, "0.0005", "two")
    gate = attach(phase, policy, cohort=(two,), program="0.0005")
    with phase._transaction() as db:
        assert gate.check(db)
    assert pending(gate)[0]["used"] == 500_000
    with pytest.raises(PhaseSpendError, match="frozen cohort"):
        attach(phase, policy, cohort=(one, two), program="0.0005")


def test_approval_spoof_replay_and_payload_leak_are_rejected(policy):
    phase = PhaseSpend(str(policy))
    gate = attach(phase, policy, snapshot=lambda: {
        "requests": 4, "credits_remaining": 382, "secret": "API-SECRET",
        "hidden_scores": [1.0], "trace_excerpt": [{"request": 4, "tool": "read_file",
        "payload": "HIDDEN-TRUTH", "api_key": "API-SECRET"}],
    })
    attempt = phase.reserve(MODEL, 1_100_000)
    phase.settle(attempt, "0.0011", "one")
    with ThreadPoolExecutor() as pool:
        future = pool.submit(phase.wait_for_spend_review)
        review = pending(gate)[0]
        with pytest.raises(PhaseSpendError, match="capability"):
            gate.approve(review["id"], operator="forged", reason="forged", approval_key="wrong")
        (gate.artifact_dir / "fake-approval.json").write_text(json.dumps({"id": review["id"], "approved": True}))
        time.sleep(0.02)
        assert not future.done()
        approve(gate, review)
        future.result(timeout=3)
    with pytest.raises(PhaseSpendError, match="already consumed"):
        approve(gate, review)
    alerts = list(gate.artifact_dir.glob(review["id"] + "-*.json"))
    assert len(alerts) == 1
    alert = alerts[0].read_text()
    assert "API-SECRET" not in alert and "HIDDEN-TRUTH" not in alert and "hidden_scores" not in alert
    assert json.loads(alert)["trace_excerpt"] == [{"request": 4, "tool": "read_file"}]


def test_unknown_charges_still_fail_closed(policy):
    phase = PhaseSpend(str(policy))
    attach(phase, policy)
    attempt = phase.reserve(MODEL, 100)
    phase.unknown(attempt)
    with pytest.raises(PhaseSpendError, match="unresolved charge"):
        phase.reserve(MODEL, 100)


def test_pause_and_no_pause_have_identical_entrant_wire_history_and_counters(policy, tmp_path):
    def run(path, threshold, should_pause):
        wires, history = [], [{"role": "user", "content": "fixed original charter"}]
        def transport(method, url, payload, headers, timeout):
            if method != "POST":
                return HTTPResponse(status=200, headers={}, body={"data": []})
            wires.append(json.dumps(payload, sort_keys=True, separators=(",", ":")))
            return HTTPResponse(status=200, headers={}, body={"model": MODEL, "id": "fixture-" + str(len(wires)), "provider": "Host",
                "choices": [{"message": {"role": "assistant", "content": "fixed answer"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0008}})
        client = OpenRouterClient(api_key="fixture", settings=OpenRouterSettings(
            provider_only=(PIN,), phase_spend_policy=str(path), max_spend_usd=0.00001,
            local_cache_dir=str(path.parent / "cache")), transport=transport)
        gate = attach(client.phase_spend, path, threshold=threshold)
        counts = {"requests": 0}
        entered = Event()
        def campaign():
            for _ in range(2):
                client.wait_for_spend_review()
                counts["requests"] += 1
                result = client.chat(model=MODEL, messages=history, max_tokens=20)
                history.append(dict(result.message))
                entered.set()
            return json.dumps(history, sort_keys=True), dict(counts)
        with ThreadPoolExecutor() as pool:
            future = pool.submit(campaign)
            if not entered.wait(3):
                future.result(timeout=1)
                raise AssertionError("mock transport did not run")
            if should_pause:
                review = pending(gate)[0]
                assert counts == {"requests": 1}
                assert len(wires) == 1
                approve(gate, review)
            result = future.result(timeout=3)
        return wires, result
    plain = tmp_path / "plain"
    plain.mkdir()
    for name in ("policy.json", "catalog.json"):
        (plain / name).write_bytes((policy.parent / name).read_bytes())
    assert run(plain / "policy.json", "10", False) == run(policy, "0.0005", True)
