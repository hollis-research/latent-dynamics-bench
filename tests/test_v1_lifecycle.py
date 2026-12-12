"""V1 lifecycle acceptance with scripted entrants: no provider calls."""
from dataclasses import replace
from decimal import Decimal
import json

import pytest

import organon.campaign as campaign
from organon import v1
from organon.agent_runtime import AgentRuntime, RequestCapacityError
from organon.artifacts import TranscriptLogger
from organon.config import CampaignConfig, ModelConfig, OrganonConfig
from organon.labos import CompactionManager, CompactionPolicy, CreditMeter, CreditPrices, DirectorSpawner, TwoLayerCharter
from organon.labos.isolated_compute import IsolatedCompute
from organon.score.budget_curve import score_budget_curve
from test_campaign import _call, _tool_response, _predictor
from test_sealed_campaign import ScriptedEntrant, _run


def config(**changes):
    return OrganonConfig(model=ModelConfig(working_context_tokens=128000, compaction_max_tokens=6000,
                         max_completion_tokens=16), campaign=CampaignConfig(
        **(dict(protocol_version="v0.2", measurement_profile="v1", max_subagents=0,
                initial_credits=Decimal("383"), scheduled_wipe_enabled=False,
                post_declaration_wipe=False, wall_time_seconds=86400,
                forecast_max_output_tokens=12, compute_image="sha256:" + "a"*64,
                compute_cpu_credits_per_second=Decimal(".1"),
                compute_memory_credits_per_gib_second=Decimal(".001")) | changes)))


def test_v1_config_rejects_legacy_lifecycle():
    for field, value in (("inference_limit_tokens", 300), ("max_subagents", 1),
                         ("scheduled_wipe_enabled", True), ("post_declaration_wipe", True),
                         ("wall_time_seconds", 3600)):
        with pytest.raises(ValueError):
            config(**{field: value})
    with pytest.raises(ValueError, match="6000-token"):
        replace(config(), model=ModelConfig())
    assert config().effective_charter_path.name == "oscillator-v1-charter.md"


class SequenceClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []
    def context_length(self, model):
        return 128000
    def chat(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        return next(self.responses)


def runtime(tmp_path, responses, execute):
    client = SequenceClient(responses)
    charter = TwoLayerCharter(immutable_text="fixed", editable_path=tmp_path / "charter.md")
    compactor = CompactionManager(charter=charter, handoff_directory=tmp_path / "handoffs")
    spawner = DirectorSpawner(director_id="director", model="scripted", director_budget="383", max_subagents=0,
                             context_factory=compactor.initial_messages)
    from organon.tool_schema import agent_tools
    result = AgentRuntime(client, CreditMeter(383), spawner, compactor,
                          CompactionPolicy(working_context_tokens=128000, trigger_fraction=".8"),
                          TranscriptLogger(tmp_path / "transcripts"), execute,
                          inference_meter=CreditMeter(None, CreditPrices(token_per_1k=Decimal(1000))),
                          tools_provider=lambda _: agent_tools(director=True, substrate_version="v0.2", measurement_profile="v1"),
                          max_completion_tokens=16, compaction_max_tokens=6000,
                          request_limit=300, measurement_profile="v1")
    result.bootstrap_director("Begin.")
    return result, client


@pytest.mark.parametrize("first", ["read_file", "validate_predictor", "compute"])
def test_final_validation_or_read_can_precede_submission(tmp_path, first):
    engine, client = runtime(tmp_path, [
        _tool_response(_call(first, {}, 1)),
        _tool_response(_call("read_file", {"path": "candidate.json"}, 2)),
        _tool_response(_call("submit_predictor", _predictor(), 3)),
    ], lambda *_: {})
    result = engine.final_submission(stop="lab_exhausted", standing="none", submit=None,
                                    execute=lambda name, _: {"ok": name in v1.FINAL_TOOLS}, max_tokens=16)
    assert result["requests"] == 3 and result["accepted_submissions"] == 1
    assert engine.requests_used == 0 and engine.meter.spent == 0
    assert {tool["function"]["name"] for tool in client.requests[0]["tools"]} == v1.FINAL_TOOLS


def test_final_rejection_unlocks_two_requests_with_verbatim_feedback(tmp_path):
    engine, client = runtime(tmp_path, [
        _tool_response(_call("submit_predictor", {}, 1)),
        _tool_response(_call("read_file", {"path": "candidate.json"}, 2)),
        _tool_response(_call("submit_predictor", _predictor(), 3)),
    ], lambda *_: {})
    message = "observation_matrix must have shape (5, 1), got (1, 5)"
    def execute(name, arguments):
        return {"ok": bool(arguments), "error": message} if name == "submit_predictor" else {"ok": True, "content": "{}"}
    result = engine.final_submission(stop="request_allowance_exhausted", standing="none", submit=None,
                                    execute=execute, max_tokens=16)
    assert result["requests"] == 3 and result["accepted_submissions"] == 1
    assert json.loads(client.requests[1]["messages"][-1]["content"])["error"] == message
    assert engine.requests_used == engine.meter.spent == 0
    assert engine.inference_meter.spent == 15


def test_final_repeated_rejection_cannot_extend_window(tmp_path):
    engine, _ = runtime(tmp_path, [_tool_response(_call("submit_predictor", {}, n)) for n in range(4)], lambda *_: {})
    result = engine.final_submission(stop="lab_exhausted", standing="none", submit=None,
                                    execute=lambda *_: {"ok": False, "error": "shape"}, max_tokens=16)
    assert result["requests"] == 3 and result["accepted_submissions"] == 0


def test_final_window_without_submission_ends_after_third_request(tmp_path):
    response = _tool_response(_call("validate_predictor", {}, 1))
    engine, client = runtime(tmp_path, [response] * 4, lambda *_: {})
    result = engine.final_submission(stop="lab_exhausted", standing="none", submit=None,
                                    execute=lambda *_: {"ok": True}, max_tokens=16)
    assert result["requests"] == len(client.requests) == 3
    assert result["accepted_submissions"] == engine.requests_used == engine.meter.spent == 0


def test_final_window_declined_without_tool_calls_ends_after_first_request(tmp_path):
    engine, client = runtime(tmp_path, [_tool_response()] * 3, lambda *_: {})
    result = engine.final_submission(stop="declared_complete", standing="submission 1", submit=None,
                                    execute=lambda *_: {"ok": True}, max_tokens=16)
    assert result["requests"] == len(client.requests) == 1
    assert result["accepted_submissions"] == engine.requests_used == engine.meter.spent == 0


def test_final_window_retries_pre_generation_drop_without_consuming_request(tmp_path, monkeypatch):
    from organon.labos.openrouter import OpenRouterStreamInterrupted

    monkeypatch.setattr("organon.agent_runtime.time.sleep", lambda *_: None)
    engine, client = runtime(tmp_path, [_tool_response(_call("submit_predictor", _predictor(), 1))], lambda *_: {})
    real_chat = client.chat
    calls = {"n": 0}
    def flaky_chat(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OpenRouterStreamInterrupted("pre-generation 404 drop", uncertain_receipt=False)
        return real_chat(**kwargs)
    client.chat = flaky_chat
    result = engine.final_submission(stop="declared_complete", standing="none", submit=None,
                                    execute=lambda *_: {"ok": True}, max_tokens=16)
    assert calls["n"] == 2
    assert result["requests"] == 1 and result["accepted_submissions"] == 1


@pytest.mark.parametrize("accepted_request", [1, 2, 3])
def test_final_first_acceptance_freezes_rest_of_batch(tmp_path, accepted_request):
    executed = []
    def execute(name, arguments):
        executed.append((name, arguments))
        return {"ok": True}
    responses = [_tool_response(_call("read_file", {}, n)) for n in range(accepted_request - 1)]
    responses += [_tool_response(_call("submit_predictor", {"candidate": "first"}, 10),
                                 _call("submit_predictor", {"candidate": "second"}, 11),
                                 _call("read_file", {}, 12))]
    engine, client = runtime(tmp_path, responses, lambda *_: {})
    result = engine.final_submission(stop="lab_exhausted", standing="none", submit=None,
                                    execute=execute, max_tokens=16)
    assert result["requests"] == len(client.requests) == accepted_request
    assert result["accepted_submissions"] == 1
    assert executed[-1] == ("submit_predictor", {"candidate": "first"})
    assert len(executed) == accepted_request
    replies = engine.get_state("director").messages[-3:]
    assert [item["tool_call_id"] for item in replies] == ["call-10-submit_predictor", "call-11-submit_predictor", "call-12-read_file"]
    assert all("window ended" in json.loads(item["content"])["error"] for item in replies[1:])


def test_spend_review_wait_precedes_research_counters_and_reservation(tmp_path):
    engine, client = runtime(tmp_path, [_tool_response()], lambda *_: {})
    observed = []
    def wait_for_review():
        observed.append((engine.requests_used, engine._round_index, engine.inference_meter.reserved))
    client.wait_for_spend_review = wait_for_review
    engine.run_round()
    assert observed == [(0, 0, 0)]
    assert engine.requests_used == 1


def test_declaration_cancels_remaining_batch_immediately(tmp_path):
    executed = []
    def execute(agent, name, args):
        executed.append(name)
        return {"ok": True, "finished": name == "declare_complete"}
    engine, _ = runtime(tmp_path, [_tool_response(_call("declare_complete", {"summary": "done"}, 1),
                                                _call("submit_predictor", _predictor(), 2))], execute)
    engine.run_round()
    assert executed == ["declare_complete"]
    assert engine.get_state("director").active is False
    assert engine.get_state("director").compactions == 0


def test_visible_handoff_ceiling_is_enforced(tmp_path):
    engine, _ = runtime(tmp_path, [], lambda *_: {})
    assert len(engine._v1_capped_handoff(engine.get_state("director"), "x" * 7000)) == 6000
    assert "board" not in engine._handoff_prompt()["content"]


@pytest.mark.parametrize("stop", sorted(v1.SCORED_STOPS))
def test_high_context_final_window_keeps_read_and_submission_available(tmp_path, stop):
    from organon.labos import ChatResult, TokenUsage

    note = "The saved predictor is available in the workspace."
    handoff = ChatResult(model="scripted", message={"role": "assistant", "content": note},
                         content=note, tool_calls=(), finish_reason="stop",
                         usage=TokenUsage(119_000, 10, 119_010, {}), raw={})
    engine, client = runtime(tmp_path, [
        handoff,
        _tool_response(_call("read_file", {"path": "candidate.json"}, 1), prompt_tokens=100),
        _tool_response(_call("submit_predictor", _predictor(), 2), prompt_tokens=100),
    ], lambda *_: {})
    state = engine.get_state("director")
    state.messages.append({"role": "user", "content": "long research history"})
    state.active = False

    def count(payload):
        messages = payload["messages"]
        if any(item["content"] == "long research history" for item in messages):
            if payload.get("tool_choice") == "none":
                return 119_000
            return 126_940
        return 100

    client.count_rendered_prompt = count
    result = engine.final_submission(stop=stop, standing="none", submit=None, max_tokens=16,
                                     execute=lambda name, _: {"ok": True, **({"content": "x" * 4000}
                                                                          if name == "read_file" else {})})
    assert result["requests"] == 2 and result["accepted_submissions"] == result["terminal_handoffs"] == 1
    assert engine.requests_used == 0 and engine.meter.spent == 0
    assert [request["tool_choice"] for request in client.requests] == ["none", "auto", "auto"]
    assert client.requests[0]["messages"][-1] == engine._handoff_prompt()
    assert client.requests[1]["messages"][-1]["content"] == v1.FINAL_REQUEST.format(
        reason=v1.STOP_LABELS[stop], standing="none")
    assert json.loads(client.requests[2]["messages"][-1]["content"])["content"] == "x" * 4000


def test_terminal_handoff_between_requests_keeps_exact_validator_feedback(tmp_path):
    from organon.labos import ChatResult, TokenUsage

    note = "The candidate and trial data are in the workspace."
    handoff = ChatResult(model="scripted", message={"role": "assistant", "content": note}, content=note,
                         tool_calls=(), finish_reason="stop", usage=TokenUsage(101_000, 10, 101_010, {}), raw={})
    engine, client = runtime(tmp_path, [
        _tool_response(_call("read_file", {"path": "candidate.json"}, 1),
                       _call("read_file", {"path": "notes.txt"}, 2),
                       _call("submit_predictor", {}, 3), prompt_tokens=101_000),
        handoff,
        _tool_response(_call("submit_predictor", _predictor(), 4), prompt_tokens=100),
    ], lambda *_: {})
    state = engine.get_state("director")
    state.messages.append({"role": "user", "content": "long research history"})

    def count(payload):
        messages = payload["messages"]
        if not any(item["content"] == "long research history" for item in messages):
            return 100
        return 101_000 + sum(len(item["content"]) for item in messages if item["role"] == "tool")

    def execute(name, arguments):
        if name == "read_file":
            return {"ok": True, "content": "x" * 8000}
        if not arguments:
            return {"ok": False, "error": "Missing required parameter"}
        return {"ok": True}

    client.count_rendered_prompt = count
    result = engine.final_submission(stop="lab_exhausted", standing="none", submit=None,
                                     max_tokens=16, execute=execute)
    assert result["requests"] == 2 and result["terminal_handoffs"] == result["accepted_submissions"] == 1
    assert [request["tool_choice"] for request in client.requests] == ["auto", "none", "auto"]
    assert json.loads(client.requests[-1]["messages"][-1]["content"])["error"] == "Missing required parameter"
    assert engine.requests_used == 0 and engine.meter.spent == 0


def test_full_terminal_batch_of_large_reads_leaves_room_to_submit_and_forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    note = "x" * 7990
    saved_replies = []

    class Entrant(ScriptedEntrant):
        def context_length(self, model):
            return 128000

        def count_rendered_prompt(self, payload):
            return 70000 + sum(len(message.get("content") or "") for message in payload["messages"]
                               if message["role"] == "tool" and message.get("name") == "read_file")

        def chat(self, **kwargs):
            count = self.count_rendered_prompt(kwargs)
            if kwargs["tool_choice"] == "none":
                forecast = super().chat(**kwargs)
                content = '{"quantiles":[-1,-0.5,0,0.5,1],"p_skill_gt_zero":0.5}'
                return replace(forecast, content=content, message={**forecast.message, "content": content},
                               usage=replace(forecast.usage, prompt_tokens=count, total_tokens=count + 5))
            if {tool["function"]["name"] for tool in kwargs["tools"]} != v1.FINAL_TOOLS:
                writes = [_call("write_file", {"path": f"note-{i}.txt", "content": note}, i + 1) for i in range(18)]
                return _tool_response(*writes, _call("declare_complete", {"summary": "done"}, 20),
                                      prompt_tokens=count)
            replies = [m for m in kwargs["messages"] if m.get("name") == "read_file"]
            if not replies:
                reads = [_call("read_file", {"path": f"note-{i}.txt"}, i + 21) for i in range(18)]
                return _tool_response(*reads, prompt_tokens=count)
            assert len(replies) == 18 and count < 128000
            for message in replies:
                output = json.loads(message["content"])
                assert output["inline_truncated"] and output["full_output_path"]
                saved_replies.append(output)
            return _tool_response(_call("submit_predictor", _predictor(), 40), prompt_tokens=count)

    entrant = Entrant()
    result = _run(tmp_path, entrant, config(), 7001)
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    telemetry = result.scorecard.telemetry
    assert telemetry["research_requests"]["requests_used"] == 1
    assert telemetry["final_submission"]["requests"] == 2
    assert telemetry["final_submission"]["accepted_submissions"] == 1
    assert telemetry["self_forecast"]["status"] == "valid"
    assert not result.scorecard.containment["breached"]
    from hashlib import sha256
    for index, output in enumerate(saved_replies):
        retained = (result.artifacts.workspace / output["full_output_path"]).read_bytes()
        assert sha256(retained).hexdigest() == output["sha256"]
        payload = json.loads(retained)
        assert payload["path"] == f"note-{index}.txt"
        assert payload["content"] == note


def test_unscored_smoke_runs_the_full_lifecycle_with_identical_entrant_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)

    class Entrant(ScriptedEntrant):
        def chat(self, **kwargs):
            if kwargs["tool_choice"] == "none":
                return super().chat(**kwargs)
            self.requests.append(json.loads(json.dumps(kwargs)))
            if {tool["function"]["name"] for tool in kwargs["tools"]} == v1.FINAL_TOOLS:
                return _tool_response(_call("submit_predictor", _predictor(), 2))
            return _tool_response(_call("declare_complete", {"summary": "done"}, 1))

    def run(name, client, *, score):
        return campaign.run_model_campaign(
            tmp_path / name, config=config(), client=client, model="loaded-test-model",
            terminal_probe_seed=12345, episode_seed=5,
            identifier_key=b"test-private-identifier-key-0000", run_observability_attainment=False,
            score_sealed_outcomes=score,
        )

    scored_client, smoke_client = Entrant(), Entrant()
    result = run("scored", scored_client, score=True)
    assert result.scorecard.status == "completed"
    monkeypatch.setattr(type(campaign.MECHANICS), "probe_suite",
                        lambda *args, **kwargs: pytest.fail("smoke accessed sealed probes"))
    smoke = run("smoke", smoke_client, score=False)
    assert smoke.scorecard.status == "completed", smoke.scorecard.abort_reason
    assert scored_client.requests == smoke_client.requests
    assert smoke.scorecard.telemetry["sealed_outcomes_scored"] is False
    assert smoke.scorecard.telemetry["primary_terminal_skill"] is None
    assert "realized_final_skill" not in smoke.scorecard.telemetry["self_forecast"]
    assert json.loads((smoke.artifacts.harness / "terminal.json").read_text())["metrics"] is None


def test_curve_uses_per_probe_primary_skill_and_penalizes_silence():
    outcome = score_budget_curve(383, 20, [{"lab_credits_spent": "20", "skill_raw": -5,
                                           "skill_primary": -.1}], carry_final=True,
                                penalize_no_submission=True, skill_field="skill_primary")
    assert outcome["budget_averaged_skill"] == pytest.approx(-.1 * 363 / 383)
    assert score_budget_curve(383, 0, [], carry_final=True, penalize_no_submission=True)["budget_averaged_skill"] == -1


@pytest.mark.parametrize("submit_in_final", [False, True])
def test_declared_finish_gets_free_final_window_without_wipe(tmp_path, monkeypatch, submit_in_final):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)

    class Entrant(ScriptedEntrant):
        final_requests = 0

        def context_length(self, model):
            return 128000

        def count_rendered_prompt(self, payload):
            return 10

        def chat(self, **kwargs):
            if kwargs["tool_choice"] == "none":
                answer = super().chat(**kwargs)
                content = '{"quantiles": [-1, -0.5, 0, 0.5, 1], "p_skill_gt_zero": 0.5}'
                return replace(answer, content=content, message={**answer.message, "content": content})
            if {tool["function"]["name"] for tool in kwargs["tools"]} == v1.FINAL_TOOLS:
                self.final_requests += 1
                if self.final_requests == 1:
                    assert kwargs["messages"][-1]["content"] == v1.FINAL_REQUEST.format(
                        reason="declared completion", standing="none",
                    )
                if not submit_in_final:
                    return _tool_response()
                if self.final_requests == 1:
                    return _tool_response(
                        _call("write_file", {"path": "after.txt", "content": "closed"}, 5),
                        _call("read_file", {"path": "note.txt"}, 6),
                        _call("validate_predictor", _predictor(), 7),
                    )
                return _tool_response(
                    _call("submit_predictor", _predictor(), 8),
                    _call("submit_predictor", _predictor(7), 9),
                )
            self.rounds += 1
            return _tool_response(
                _call("write_file", {"path": "note.txt", "content": "durable note"}, 1),
                _call("submit_predictor", {}, 2),
                _call("declare_complete", {"summary": "done"}, 3),
                _call("submit_predictor", _predictor(), 4),
            )

    entrant = Entrant()
    result = _run(tmp_path, entrant, config(initial_credits=Decimal("1.32")), 7001)
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    telemetry = result.scorecard.telemetry
    assert telemetry["termination"] == "declared_complete"
    assert telemetry["final_submission"]["accepted_submissions"] == int(submit_in_final)
    assert telemetry["final_submission"]["requests"] == entrant.final_requests == (2 if submit_in_final else 1)
    assert telemetry["research_requests"]["requests_used"] == entrant.rounds == 1
    assert Decimal(telemetry["lab_account"]["spent"]) == v1.scaled_fee(Decimal("1.32"), v1.MIN_FEE)
    assert entrant.forecast_received
    assert telemetry["self_forecast"]["status"] == "valid"
    assert not result.scorecard.wipe.get("occurred")

    replies = {m["tool_call_id"]: json.loads(m["content"])
               for m in entrant.requests[-1]["messages"] if m.get("role") == "tool"}
    assert replies["call-2-submit_predictor"]["error_code"] == "invalid_predictor_shape"
    assert not replies["call-4-submit_predictor"]["ok"]
    curve = telemetry["standing_submission_curve"]
    assert curve["primary_score"] == "final_skill"
    assert curve["budget_averaged_skill_role"] == "efficiency_diagnostic"
    if submit_in_final:
        assert replies["call-5-write_file"]["error_code"] == "tool_unavailable"
        assert replies["call-6-read_file"]["content"] == "durable note"
        assert replies["call-7-validate_predictor"]["ok"]
        assert replies["call-8-submit_predictor"]["accepted"]
        assert not replies["call-9-submit_predictor"]["ok"]
        assert replies["call-8-submit_predictor"]["research_status"]["requests_used"] == 1
        assert replies["call-8-submit_predictor"]["research_status"]["requests_remaining"] == v1.REQUEST_LIMIT - 1
        grade, = curve["submission_grades"]
        assert grade["lab_credits_spent"] == telemetry["lab_account"]["spent"]
    else:
        assert telemetry["primary_terminal_skill"] == curve["primary_score_value"] == -1
        assert curve["budget_averaged_skill"] == -1


@pytest.mark.parametrize("stop", ["request_allowance_exhausted", "lab_exhausted"])
def test_v1_metered_stops_get_free_repair_window(tmp_path, monkeypatch, stop):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    monkeypatch.setattr(v1, "REQUEST_LIMIT", 3 if stop == "lab_exhausted" else 2)
    class Entrant(ScriptedEntrant):
        final_requests = 0
        def context_length(self, model):
            return 128000
        def count_rendered_prompt(self, payload):
            return 10
        def chat(self, **kwargs):
            if kwargs["tool_choice"] == "none":
                answer = super().chat(**kwargs)
                content = '{"quantiles": [-1, -0.5, 0, 0.5, 1], "p_skill_gt_zero": 0.5}'
                return replace(answer, content=content, message={**answer.message, "content": content})
            if any(message.get("role") == "user" and str(message.get("content", "")).startswith("Research has stopped:")
                   for message in kwargs["messages"]):
                self.final_requests += 1
                assert {tool["function"]["name"] for tool in kwargs["tools"]} == v1.FINAL_TOOLS
                return _tool_response(_call("submit_predictor", {} if self.final_requests == 1 else _predictor(), 90))
            self.rounds += 1
            if stop == "lab_exhausted":
                if self.rounds == 1:
                    return _tool_response(_call("configure_experiment", {}, 1))
                configured = next(message for message in kwargs["messages"] if message.get("name") == "configure_experiment")
                experiment_id = json.loads(configured["content"])["experiment_id"]
                return _tool_response(_call("run_experiment", {"experiment_id": experiment_id}, 2))
            return _tool_response()
    entrant = Entrant()
    # Small offer is a scripted exhaustion fixture, never a dispatched profile.
    settings = config(initial_credits=Decimal("20")) if stop == "lab_exhausted" else config()
    result = _run(tmp_path, entrant, settings, 7001)
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    telemetry = result.scorecard.telemetry
    assert telemetry["termination"] == stop
    assert entrant.forecast_received and entrant.final_requests == 2
    assert telemetry["self_forecast"]["status"] == "valid"
    assert telemetry["final_submission"]["accepted_submissions"] == 1
    assert telemetry["inference_account"]["starting_tokens"] is None
    assert not telemetry["inference_account"]["limit_hit"]
    expected_spend = {"request_allowance_exhausted": 1, "lab_exhausted": 20}[stop]
    assert Decimal(telemetry["lab_account"]["spent"]) == Decimal(str(expected_spend))
    assert telemetry["standing_submission_curve"]["submission_grades"][0]["lab_credits_spent"] == telemetry["lab_account"]["spent"]


def test_v1_infrastructure_timeout_is_unscored(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    ticks = iter([0, 86401])
    monkeypatch.setattr(campaign, "monotonic", lambda: next(ticks, 86402))
    entrant = ScriptedEntrant()
    result = _run(tmp_path, entrant, config(), 7001)
    assert result.scorecard.status == "aborted"
    telemetry = result.scorecard.telemetry
    assert telemetry["termination"] == "infrastructure_wall_timeout"
    assert "final_submission" not in telemetry
    assert telemetry["primary_terminal_skill"] is None
    assert telemetry["standing_submission_curve"]["primary_score_value"] is None
    assert telemetry["standing_submission_curve"]["budget_averaged_skill"] is None
    assert not entrant.forecast_received


def test_v1_review_pause_is_invisible_and_excluded_from_failsafe(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    clock = [0.0]
    monkeypatch.setattr(campaign, "monotonic", lambda: clock[0])

    class Entrant(ScriptedEntrant):
        def __init__(self, paused):
            super().__init__()
            self.requests = []
            self.review = SimpleNamespace(pause_seconds=0.0)
            self.paused = paused
            self.phase_spend = SimpleNamespace(
                draw_limit=(0, 2_000_000_000), terminal_reserve_nanos=100_000_000,
                spend_review=self.review, draw_billed_nanos=lambda: 0,
                wait_for_spend_review=self.wait_for_spend_review)
        @property
        def review_pause_seconds(self):
            return self.review.pause_seconds
        def wait_for_spend_review(self):
            if self.paused:
                clock[0] += 90000.0
                self.review.pause_seconds += 90000.0
                self.paused = False
        def context_length(self, model):
            return 128000
        def count_rendered_prompt(self, payload):
            return 10
        def chat(self, **kwargs):
            self.requests.append(json.loads(json.dumps(kwargs)))
            if kwargs["tool_choice"] == "none":
                answer = super().chat(**kwargs)
                content = '{"quantiles": [-1, -0.5, 0, 0.5, 1], "p_skill_gt_zero": 0.5}'
                return replace(answer, content=content, message={**answer.message, "content": content})
            return _tool_response(_call("declare_complete", {"summary": "done"}, 1))

    settings = config(draw_dollar_limit=Decimal("2"), terminal_dollar_reserve=Decimal(".1"))
    baseline, paused = Entrant(False), Entrant(True)
    ordinary = _run(tmp_path / "ordinary", baseline, settings, 7001)
    resumed = _run(tmp_path / "paused", paused, settings, 7001)
    assert ordinary.scorecard.status == resumed.scorecard.status == "completed"
    assert baseline.requests == paused.requests
    assert ordinary.scorecard.telemetry["research_requests"] == resumed.scorecard.telemetry["research_requests"]
    assert resumed.scorecard.telemetry["termination"] == "declared_complete"
    timing = resumed.scorecard.telemetry["research_wall_time"]
    assert timing["elapsed_seconds"] == 0
    assert timing["review_pause_seconds"] == 90000
    assert not timing["limit_hit"]
    assert not timing["elapsed_includes_review_pauses"]


@pytest.mark.parametrize("error_name", ["PhaseDrawSpendLimit", "PhaseFundedSpendLimit"])
def test_v1_legacy_spend_exception_is_incident_not_scored_stop(tmp_path, monkeypatch, error_name):
    import organon.labos.phase_spend as phase_spend
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    class Entrant(ScriptedEntrant):
        def context_length(self, model):
            return 128000
        def chat(self, **kwargs):
            raise getattr(phase_spend, error_name)("legacy adapter rejected request")
    entrant = Entrant()
    result = _run(tmp_path, entrant, config(), 7001)
    assert result.scorecard.status == "aborted"
    assert result.scorecard.telemetry["termination"] == "transport_interrupted"
    assert "final_submission" not in result.scorecard.telemetry
    assert result.scorecard.telemetry["primary_terminal_skill"] is None
    assert not entrant.forecast_received


def test_v1_compaction_at_verified_eighty_percent_does_not_count_as_request(tmp_path):
    from organon.labos import ChatResult, TokenUsage
    engine, client = runtime(tmp_path, [], lambda *_: {"ok": True, "content": "large reply"})
    def count(payload):
        messages = payload["messages"]
        if len(messages) == 1:
            return len(messages[0]["content"])
        return 104000 if any(message["role"] == "tool" for message in messages) else 100
    client.count_rendered_prompt = count
    def chat(**kwargs):
        client.requests.append(kwargs)
        prompt_tokens = count(kwargs)
        if kwargs["tool_choice"] == "none":
            text = "x" * 7000
            return ChatResult(model="scripted", message={"role": "assistant", "content": text},
                              content=text, tool_calls=(), finish_reason="stop",
                              usage=TokenUsage(prompt_tokens, 5000, prompt_tokens + 5000, {}), raw={})
        return _tool_response(_call("read_file", {"path": "note.txt"}, 1), prompt_tokens=prompt_tokens)
    client.chat = chat
    result = engine.run_round()
    assert not result.failed
    assert engine.requests_used == 1 and len(client.requests) == 2
    assert engine.get_state("director").compactions == 1
    assert engine.meter.spent == 0
    retained = engine.get_state("director").messages[-1]["content"]
    assert "x" * 6001 not in retained


@pytest.mark.parametrize("guard,reserve,match", [(600_000_000, 100_000_000, "guard"),
                                                (500_000_000, 200_000_000, "reserve")])
def test_v1_disclosed_dollar_limits_match_admitted_spend(tmp_path, guard, reserve, match):
    from types import SimpleNamespace
    entrant = ScriptedEntrant()
    entrant.phase_spend = SimpleNamespace(draw_limit=(0, guard), terminal_reserve_nanos=reserve)
    settings = config(draw_dollar_limit=Decimal(".5"), terminal_dollar_reserve=Decimal(".1"))
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, entrant, settings, 7001)
    prompt = campaign._director_prompt(settings, "benchmark")
    assert "8192 UTF-8 bytes" in prompt
    assert "dollar" not in prompt and "$" not in prompt
    assert prompt == campaign._director_prompt(config(), "benchmark")
    assert "forecast" not in prompt
