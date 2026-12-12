"""Independent D11 blind lifecycle audit; offline, no provider or GPU access."""
from dataclasses import replace
from decimal import Decimal
import json

import pytest

from organon import campaign, v1
from organon.labos.isolated_compute import IsolatedCompute
from test_campaign import _call, _predictor, _tool_response
from test_sealed_campaign import ScriptedEntrant, _run
from test_v1_lifecycle import config, runtime


@pytest.mark.parametrize("tools", [
    ("read_file", "validate_predictor", "submit_predictor"),
    ("validate_predictor", "read_file", "submit_predictor"),
    ("read_file", "validate_predictor", "validate_predictor"),
])
def test_blind_real_router_final_tools_free_and_optional(tmp_path, monkeypatch, tools):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    monkeypatch.setattr(v1, "REQUEST_LIMIT", 1)

    class Entrant(ScriptedEntrant):
        requests = None
        final_count = 0
        def context_length(self, model):
            return 128000
        def count_rendered_prompt(self, payload):
            return 10
        def chat(self, **kwargs):
            if self.requests is None:
                self.requests = []
            self.requests.append(json.loads(json.dumps(kwargs)))
            if kwargs["tool_choice"] == "none":
                answer = super().chat(**kwargs)
                content = '{"quantiles": [-1, -0.5, 0, 0.5, 1], "p_skill_gt_zero": 0.5}'
                return replace(answer, content=content, message={**answer.message, "content": content})
            if any(m.get("role") == "user" and str(m.get("content", "")).startswith("Research has stopped:")
                   for m in kwargs["messages"]):
                tool = tools[self.final_count]
                self.final_count += 1
                args = {"path": "charter.md"} if tool == "read_file" else _predictor()
                return _tool_response(_call(tool, args, self.final_count + 100))
            return _tool_response()

    entrant = Entrant()
    result = _run(tmp_path, entrant, config(), 7001)
    telemetry = result.scorecard.telemetry
    assert result.scorecard.status == "completed"
    assert telemetry["termination"] == "request_allowance_exhausted"
    assert telemetry["final_submission"]["requests"] == entrant.final_count == 3
    assert telemetry["final_submission"]["accepted_submissions"] == int(tools[-1] == "submit_predictor")
    assert Decimal(telemetry["lab_account"]["spent"]) == Decimal("0.5")
    assert telemetry["research_requests"]["requests_used"] == 1
    replies = [json.loads(m["content"]) for m in entrant.requests[-1]["messages"] if m.get("role") == "tool"]
    assert all(reply["ok"] is True for reply in replies)
    assert len(replies) == 3
    assert all(reply["research_status"]["requests_used"] == 1 for reply in replies)


def test_blind_acceptance_blocks_same_response_mutations_and_keeps_call_pairing(tmp_path):
    calls = [
        _call("submit_predictor", {}, 1),
        _call("validate_predictor", _predictor(), 2),
        _call("submit_predictor", _predictor(), 3),
        _call("submit_predictor", _predictor(999), 4),
        _call("write_file", {"path": "after.txt", "content": "bad"}, 5),
    ]
    executed = []
    def execute(name, arguments):
        executed.append(name)
        return {"ok": bool(arguments)}
    engine, client = runtime(tmp_path, [_tool_response(*calls)], lambda *_: {})
    result = engine.final_submission(stop="lab_exhausted", standing="none", submit=None,
                                     execute=execute, max_tokens=16)
    assert executed == ["submit_predictor", "validate_predictor", "submit_predictor"]
    assert result["accepted_submissions"] == len(client.requests) == 1
    messages = engine.get_state("director").messages
    assert [m["tool_call_id"] for m in messages if m.get("role") == "tool"] == [c.id for c in calls]
    assert engine.requests_used == engine.meter.spent == 0


def test_blind_all_disclosure_bytes_independent_of_review_amount():
    assert campaign.campaign_disclosure(config()) == campaign.campaign_disclosure(config(
        draw_dollar_limit=Decimal("20"), terminal_dollar_reserve=Decimal("1")))
    rendered = json.dumps(campaign.campaign_disclosure(config())).lower()
    assert "dollar" not in rendered and "$" not in rendered
    assert not ({"dollar_runaway_guard", "funded_program_stop"} & v1.SCORED_STOPS)
