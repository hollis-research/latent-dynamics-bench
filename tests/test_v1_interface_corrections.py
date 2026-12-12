"""V1 lifecycle facts, purchase receipts, and accepted-submission progress."""

from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from organon.sim import SimulatorProcess
from organon.tool_schema import agent_tools
from test_tool_router import _constant_predictor
from test_v1_lifecycle import runtime
from test_v1_tools import router


def _call(router, name, **arguments):
    return router.execute("director", name, arguments)


def _assert_receipt(reply, router, *, charge, original, reused):
    assert reply["ok"] is True
    assert Decimal(reply["credits_charged"]) == Decimal(charge)
    assert Decimal(reply["original_credits_charged"]) == Decimal(original)
    assert reply["receipt_reused"] is reused
    assert reply["credits_remaining"] == str(router.credits.remaining)
    assert reply["credits_remaining"] == reply["research_status"]["lab_credits_remaining"]


def test_real_router_and_simulator_preserve_completed_trial_identity(router):
    """Use the actual simulator identity and lifecycle, not the fixed-ID fake."""
    with SimulatorProcess(1701, cwd=Path(__file__).resolve().parents[1]) as simulator:
        router.simulator = simulator
        simulator.run = Mock(wraps=simulator.run)
        simulator.build_instrument = Mock(wraps=simulator.build_instrument)
        config = {"duration": 0.05, "episode_seed": 7}
        configured = _call(router, "configure_experiment", **config)
        experiment_id = configured["experiment_id"]
        assert configured["status"] == "configured"
        built = _call(router, "build_instrument", center=1, quality=1, port=0)
        _assert_receipt(built, router, charge=50, original=50, reused=False)
        attached = _call(router, "attach_instrument", experiment_id=experiment_id,
                         instrument_id=built["instrument_id"])
        assert attached["ok"] is True
        first = _call(router, "run_experiment", experiment_id=experiment_id)
        _assert_receipt(first, router, charge=20, original=20, reused=False)
        assert first["instrument_readouts"]
        assert len(router.ledger.records()) == 1

        # Explicit defaults and the original partial configuration identify the
        # same completed trial; neither call clears attachments or run state.
        for arguments in (config, configured["config"]):
            repeated = _call(router, "configure_experiment", **arguments)
            assert repeated["experiment_id"] == experiment_id
            assert repeated["status"] == "complete"
        error = _call(router, "attach_instrument", experiment_id=experiment_id,
                      instrument_id=built["instrument_id"])
        assert error["ok"] is False
        assert error["error_code"] == "invalid_operation_order"
        assert error["details"] == {"experiment_id": experiment_id,
                                    "current_state": "complete", "required_state": "configured"}

        # A separate priced action makes stale original balances detectable.
        assert _call(router, "list_files")["ok"] is True
        before_replay = router.credits.spent
        replayed_build = _call(router, "build_instrument", center=1, quality=1, port=0)
        _assert_receipt(replayed_build, router, charge=0, original=50, reused=True)
        assert replayed_build["instrument_id"] == built["instrument_id"]
        assert replayed_build["credits_remaining"] != built["credits_remaining"]
        replayed_run = _call(router, "run_experiment", experiment_id=experiment_id)
        _assert_receipt(replayed_run, router, charge=0, original=20, reused=True)
        assert replayed_run["digest"] == first["digest"]
        assert replayed_run["readout"] == first["readout"]
        assert replayed_run["ledger_sequence"] == first["ledger_sequence"]
        assert replayed_run["credits_remaining"] != first["credits_remaining"]
        assert router.credits.spent == before_replay
        assert simulator.run.call_count == simulator.build_instrument.call_count == 1
        assert len(router.ledger.records()) == 1

        distinct = _call(router, "configure_experiment", **{**config, "episode_seed": 8})
        assert distinct["experiment_id"] != experiment_id
        assert distinct["status"] == "configured"
        assert _call(router, "attach_instrument", experiment_id=distinct["experiment_id"],
                     instrument_id=built["instrument_id"])["ok"] is True
        second = _call(router, "run_experiment", experiment_id=distinct["experiment_id"])
        _assert_receipt(second, router, charge=20, original=20, reused=False)
        assert simulator.run.call_count == 2
        assert len(router.ledger.records()) == 2


@pytest.mark.parametrize("purchase,fail_flag,price", [
    ("build_instrument", "fail_build", 50), ("run_experiment", "fail_run", 20),
])
def test_interrupted_purchase_retry_reports_zero_current_charge(router, purchase, fail_flag, price):
    built = _call(router, "build_instrument", center=2, quality=1, port=0) if purchase == "run_experiment" else None
    configured = _call(router, "configure_experiment") if purchase == "run_experiment" else None
    arguments = ({"experiment_id": configured["experiment_id"]} if configured else
                 {"center": 1, "quality": 1, "port": 0})
    before = router.credits.spent
    setattr(router.simulator, fail_flag, True)
    assert _call(router, purchase, **arguments)["ok"] is False
    assert router.credits.spent == before + price
    if configured:
        assert _call(router, "configure_experiment")["status"] == "run_started"
        error = _call(router, "attach_instrument", **arguments, instrument_id=built["instrument_id"])
        assert error["details"]["current_state"] == "run_started"
        assert error["details"]["required_state"] == "configured"
    assert _call(router, "list_files")["ok"] is True
    before_retry = router.credits.spent
    setattr(router.simulator, fail_flag, False)
    retried = _call(router, purchase, **arguments)
    _assert_receipt(retried, router, charge=0, original=price, reused=False)
    _assert_receipt(_call(router, purchase, **arguments), router, charge=0, original=price, reused=True)
    assert router.credits.spent == before_retry


@pytest.mark.parametrize("case,accepted,reset", [
    ("first_equals_default", True, True),
    ("identical_resubmission", True, False),
    ("changed_resubmission", True, True),
    ("rejected", False, False),
    ("rejected_before_first", False, False),
    ("first_differs_from_default", True, True),
])
def test_submission_progress_uses_prior_accepted_state_and_payload(router, tmp_path, case, accepted, reset):
    engine, _ = runtime(tmp_path, [], router.execute)
    router.request_status = engine.request_status
    router.progress_observer = engine.observe_priced_progress
    payload = _constant_predictor([0] * 5)
    router.initialize_default_predictor(payload)
    assert router._v1_status()["standing_submission"] == "none"
    if case in {"identical_resubmission", "changed_resubmission", "rejected"}:
        engine.requests_used = 3
        assert router.execute("director", "submit_predictor", payload)["accepted"] is True
    before_count = router.predictor_submission_count
    before_source = router.current_predictor_source
    previous_request = engine.last_submission_request
    engine.requests_used = 9
    candidate = deepcopy(payload)
    if case in {"changed_resubmission", "first_differs_from_default"}:
        candidate["observation_bias"][0] = 1.0
    if case.startswith("rejected"):
        candidate["observation_map"] = []
    result = router.execute("director", "submit_predictor", candidate)
    assert result["ok"] is accepted
    assert router.predictor_submission_count == before_count + int(accepted)
    assert engine.last_submission_request == (9 if reset else previous_request)
    assert result["research_status"]["requests_since_submission_changed"] == (
        0 if reset else 9 - previous_request)
    if accepted:
        assert router.current_predictor_source == "agent_submission"
        assert result["research_status"]["standing_submission"] != "none"
    else:
        assert router.current_predictor_payload == payload
        assert router.current_predictor_source == before_source


def test_v1_schemas_disclose_identity_lifecycle_and_receipt_accounting():
    def descriptions(profile):
        return {tool["function"]["name"]: tool["function"]["description"]
                for tool in agent_tools(director=True, measurement_profile=profile)}
    legacy = descriptions(None)
    current = descriptions("v1")
    assert "sampling interval only" in current["configure_experiment"]
    assert "q'' = -w0^2 q" in current["build_instrument"]
    assert "Identical complete configurations" in current["configure_experiment"]
    assert "different episode_seed identifies a distinct trial" in current["configure_experiment"]
    assert "cannot be added after the run starts or completes" in current["attach_instrument"]
    assert "current_state and required_state" in current["attach_instrument"]
    for name in ("build_instrument", "run_experiment"):
        assert "replays and retries of that purchase cost 0" in current[name]
        assert "credits_charged is this call's charge" in current[name]
        assert "credits_remaining is the current balance" in current[name]
        assert "original_credits_charged" in current[name]
        assert "original_credits_charged" not in legacy[name]
    assert descriptions(None) == legacy
