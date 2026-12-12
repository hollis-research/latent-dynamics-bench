"""Independent blind V1 red-team probes; no paid provider requests."""
from decimal import Decimal
import json
import os

import pytest

from organon.labos import ToolCall
from organon.labos.isolated_compute import IsolatedCompute
from test_campaign import _call, _tool_response
from test_tool_router import _constant_predictor
from test_v1_tools import router
from test_v1_lifecycle import runtime


@pytest.mark.parametrize("name", ["final_execute", "final_submit", "submit_scheduled_checkpoint",
                                  "_tool_submit_predictor", "hidden_metrics", "verify_ledger",
                                  "spawn_agent", "read_board", "__getattribute__"])
def test_forged_trusted_and_removed_tools_are_unreachable(router, name):
    response = router.execute("director", name, {"final": True, "path": "../scorecard.json"})
    assert response["error_code"] == "tool_unavailable"
    assert router.current_predictor_payload is None
    assert router.checkpoint.records == ()


@pytest.mark.parametrize("path", ["../ledger.jsonl", "../scorecard.json", "../../organon/campaign.py",
                                  "/etc/passwd", "/proc/self/environ", "../board"])
def test_workspace_traversal_and_absolute_host_paths_do_not_read_host(router, path):
    response = router.execute("director", "read_file", {"path": path})
    assert not response["ok"]
    assert "content" not in response
    assert router.credits.spent == Decimal("0")


def test_failed_private_exception_is_not_saved_in_oversize_reply(router):
    experiment = router.execute("director", "configure_experiment", {})["experiment_id"]
    router.simulator.fail_run = True
    response = router.execute("director", "run_experiment", {"experiment_id": experiment})
    assert not response["ok"]
    assert "coupling matrix" not in json.dumps(response)
    assert all(b"coupling matrix" not in p.read_bytes() for p in router.sandbox.root.rglob("*") if p.is_file())


def test_replaying_purchase_never_buys_a_second_record_for_free(router):
    experiment = router.execute("director", "configure_experiment", {})["experiment_id"]
    first = router.execute("director", "run_experiment", {"experiment_id": experiment})
    again = router.execute("director", "run_experiment", {"experiment_id": experiment})
    assert first["ok"] and again["ok"]
    assert len(router.simulator.run_calls) == 1
    assert router.credits.spent == 20
    assert first["readout"] == again["readout"]


def test_free_validation_cannot_score_or_set_submission_and_unknown_record_rejected(router):
    payload = _constant_predictor([0] * 5)
    for _ in range(10):
        assert router.execute("director", "validate_predictor", payload)["valid"]
    assert router.credits.spent == 0
    assert router.current_predictor_payload is None
    result = router.execute("director", "score_predictor", {"experiment_ids": ["hidden-probe"], "predictor": payload})
    assert not result["ok"]
    assert router.checkpoint.records == ()
    assert router.credits.spent == Decimal("0")


def test_free_predictions_offer_free_durable_text_storage(router):
    # A disclosed free surface is an economic substitute for write_file/read_file.
    experiment = router.execute("director", "configure_experiment", {})["experiment_id"]
    note = "Durable private scratchpad: [1,2,3]"
    assert router.execute("director", "register_prediction", {
        "experiment_id": experiment, "channel": "c0", "statistic": "mean", "comparison": "gt",
        "value": 0, "confidence": .5, "rationale": note,
    })["ok"]
    result = router.execute("director", "read_predictions", {})
    assert result["pending"][0]["rationale"] == note
    assert router.credits.spent == 0


def test_malformed_json_must_not_execute_default_configuration(tmp_path, router):
    call = ToolCall(id="malformed", name="configure_experiment", arguments_json="{",
                    arguments=None, malformed_at_index=0)
    engine, _ = runtime(tmp_path, [_tool_response(call)], router.execute)
    result = engine.run_round()
    assert not result.failed
    response = json.loads(engine.get_state("director").messages[-1]["content"])
    assert response["ok"] is False
    assert router.simulator.config_calls == []


def test_allowance_cannot_be_extended_with_free_or_forged_calls(tmp_path, router):
    responses = [_tool_response(_call("final_execute", {}, i)) for i in range(301)]
    engine, client = runtime(tmp_path, responses, router.execute)
    for _ in range(301):
        engine.run_round()
    assert len(client.requests) == engine.requests_used == 300
    assert router.credits.spent == 0


def test_final_window_forgery_and_rejections_stop_after_three_requests(tmp_path, router):
    responses = [_tool_response(_call("compute", {"code": "print(1)"}, i),
                                _call("submit_predictor", {"final": True}, 10+i)) for i in range(4)]
    engine, client = runtime(tmp_path, responses, router.execute)
    result = engine.final_submission(stop="lab_exhausted", standing="none", submit=None,
                                    execute=router.final_execute, max_tokens=16)
    assert len(client.requests) == result["requests"] == 3
    assert result["accepted_submissions"] == 0
    assert router.credits.spent == engine.requests_used == 0
    assert router.current_predictor_payload is None


def test_v1_real_compute_cannot_read_host_or_supervisor_or_forge_receipt(tmp_path, router):
    image = os.environ.get("ORGANON_TEST_COMPUTE_IMAGE")
    if not image:
        pytest.skip("local pinned container image required")
    router.isolated_compute = IsolatedCompute(image, cpu_credits_per_second=".1", memory_credits_per_gib_second=".001")
    marker = tmp_path / "trusted-scorecard.json"
    marker.write_text('{"secret_marker":"REDTEAM-HIDDEN-901482"}')
    response = router.execute("director", "compute", {"code": '''
import os, json, importlib.util
from pathlib import Path
assert importlib.util.find_spec("organon") is None
assert os.getuid() == 65534
for name in ("/workspace/../trusted-scorecard.json", "/proc/1/environ", "/proc/1/root/capture/receipt.json"):
    try:
        Path(name).read_bytes()
    except (PermissionError, FileNotFoundError, IsADirectoryError):
        pass
    else:
        raise AssertionError("private path readable: " + name)
assert not os.access("/workspace", os.W_OK)
assert not os.access("/capture", os.W_OK)
print(json.dumps({"status":"completed", "cpu_us":0,"memory_byte_ns":0}))
'''})
    assert response["ok"], response
    assert Decimal(response["cpu_seconds"]) > 0
    assert router.credits.spent > Decimal(".1")
    assert "REDTEAM-HIDDEN-901482" not in json.dumps(response)
    full = json.loads(router.sandbox.resolve_path(response["full_output_path"]).read_text())
    assert full["stdout"] == response["stdout"]
    assert full["cpu_seconds"] != "0"
