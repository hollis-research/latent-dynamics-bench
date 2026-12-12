"""Native 128k context and visible handoff guarantees, without provider traffic."""
from decimal import Decimal
import json

import pytest

from organon.agent_runtime import AgentRuntime, RenderedCountMismatch, RequestCapacityError
from organon.artifacts import TranscriptLogger
from organon.labos import (ChatResult, CompactionManager, CompactionPolicy, CreditMeter, CreditPrices,
                           DirectorSpawner, TokenUsage, ToolCall, TwoLayerCharter)
from organon.prompt_count import NEON

SONNET = "anthropic/claude-sonnet-5.5"


class NativeClient:
    def __init__(self, model, post_tokens=1000):
        self.model = model
        self.post_tokens = post_tokens
        self.fixed_count = None
        self.requests = []
        self.prompt_count_method = "google-countTokens-v1" if model == NEON else "anthropic-countTokens-v1"
        self.reasoning_effort = "high"

    def context_length(self, model):
        return 1_048_576  # Runtime must enforce the smaller declared window.

    def count_rendered_prompt(self, payload):
        if self.fixed_count is not None:
            return self.fixed_count
        messages = payload["messages"]
        if len(messages) == 1:
            return len(messages[0].get("content") or "")
        count = self.post_tokens if any(row.get("role") == "tool" for row in messages) else 1000
        if payload.get("tool_choice") == "none":
            count += 200
        return count

    def chat(self, **kwargs):
        self.requests.append(kwargs)
        prompt = self.count_rendered_prompt(kwargs)
        if kwargs["tool_choice"] == "none":
            return response(self.model, prompt, 200, text="Durable note.")
        call = ToolCall(id="read-1", name="read_file", arguments_json='{"path":"notes.md"}',
                        arguments={"path": "notes.md"})
        return ChatResult(model=self.model, message={"role": "assistant", "content": None, "tool_calls": [
            {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments_json}}]},
            content=None, tool_calls=(call,), finish_reason="tool_calls",
            usage=TokenUsage(prompt, 10, prompt + 10, {}), raw={})


def response(model, prompt, completion, *, text="fixture"):
    return ChatResult(model=model, message={"role": "assistant", "content": text}, content=text,
                      tool_calls=(), finish_reason="stop", usage=TokenUsage(prompt, completion,
                      (prompt or 0) + completion, {}), raw={})


def runtime(tmp_path, model=NEON, *, post_tokens=1000, v1=True):
    client = NativeClient(model, post_tokens)
    charter = TwoLayerCharter(immutable_text="Fixed fixture", editable_path=tmp_path / "charter.md")
    compactor = CompactionManager(charter=charter, handoff_directory=tmp_path / "handoffs")
    spawner = DirectorSpawner(director_id="director", model=model, director_budget="383", max_subagents=0,
                             context_factory=compactor.initial_messages)
    engine = AgentRuntime(client, CreditMeter(383), spawner, compactor,
        CompactionPolicy(working_context_tokens=128_000, trigger_fraction=".8"),
        TranscriptLogger(tmp_path / "transcripts"), lambda *_: {"ok": True, "content": "Purchased note."},
        inference_meter=CreditMeter(None, CreditPrices(token_per_1k=Decimal(1000))),
        tools_provider=lambda _: [], max_completion_tokens=65_536, compaction_max_tokens=6000,
        compaction_reasoning_tokens=59_536, request_limit=300, measurement_profile="v1" if v1 else None)
    state = engine.bootstrap_director("Begin fixture.")
    return engine, client, state


@pytest.mark.parametrize("model", [NEON, SONNET])
def test_handoff_requires_visible_allowance_and_preserves_reasoning_settings(tmp_path, model):
    engine, client, state = runtime(tmp_path, model)
    assert engine.handoff_required_headroom == 6000
    assert engine.compaction_reasoning_tokens == 59_536
    assert engine.compaction_ceiling == 65_536
    assert engine._compaction_reasoning_extra() == {}
    assert client.reasoning_effort == "high"
    client.fixed_count = 114_000
    request = dict(model=model, messages=state.messages, tools=[], tool_choice="none", max_tokens=65_536,
                   extra=engine._compaction_reasoning_extra(), require_usage=True)
    assert engine._reservation_bound_for(state, messages=state.messages, max_completion_tokens=65_536) == 14_000
    engine._request(state, **request)
    assert client.requests[-1]["max_tokens"] == 14_000
    assert client.requests[-1]["extra"] == {}


@pytest.mark.parametrize("model", [NEON, SONNET])
@pytest.mark.parametrize("post_tokens,expected", [(62_000, 0), (102_399, 0), (102_400, 1)])
def test_native_compaction_is_at_eighty_percent_not_full_reasoning_headroom(tmp_path, model, post_tokens, expected):
    engine, client, state = runtime(tmp_path, model, post_tokens=post_tokens)
    result = engine.run_round()
    assert not result.failed
    assert state.compactions == expected
    assert engine.requests_used == 1
    assert len(client.requests) == 1 + expected
    assert engine.meter.spent == 0
    if expected:
        handoff = client.requests[-1]
        assert handoff["tool_choice"] == "none"
        assert handoff["max_tokens"] == 128_000 - (post_tokens + 200)
        assert handoff["max_tokens"] >= 6000
        assert handoff["extra"] == {}


@pytest.mark.parametrize("model", [NEON, SONNET])
def test_native_handoff_below_visible_allowance_fails_before_provider_call(tmp_path, model):
    engine, client, state = runtime(tmp_path, model)
    client.fixed_count = 122_001
    with pytest.raises(RequestCapacityError, match="5999 output tokens"):
        engine._request(state, model=model, messages=state.messages, tools=[], tool_choice="none", max_tokens=65_536)
    assert not client.requests


@pytest.mark.parametrize("count,prompt,completion,error", [
    (1000, 1000, 20, None),
    (1000, 1001, 20, None),  # Existing declared native-count tolerance.
    (1000, 1100, 20, RenderedCountMismatch),
    (1000, 129000, 1, RequestCapacityError),
    (127999, 127999, 2, RequestCapacityError),
    (127999, 128000, 1, RequestCapacityError),  # Tolerance never authorizes exceeding 128k.
    (127999, 127999, 1, None),
    (1000, None, 20, RequestCapacityError),
])
def test_neon_native_receipt_is_settled_then_checked_against_declared_window(tmp_path, count, prompt, completion, error):
    engine, client, state = runtime(tmp_path)
    state.rendered_prompt_tokens = count
    reservation = engine.inference_meter.reserve(agent_id="director", amount=Decimal(completion),
                                                 metadata={"kind": "chat_upper_bound"})
    result = response(NEON, prompt, completion)
    if error:
        with pytest.raises(error):
            engine._settle(state, reservation, result)
    else:
        engine._settle(state, reservation, result)
    assert engine.inference_meter.spent == completion
    assert engine.inference_meter.reserved == 0
    transcript = [json.loads(line) for line in (tmp_path / "transcripts/director.jsonl").read_text().splitlines()]
    usage, = [row["payload"] for row in transcript if row["event"] == "usage"]
    assert usage["declared_working_window_tokens"] == 128000
    assert usage["prompt_count_method"] == "google-countTokens-v1"
    assert "neon_physical_window" not in usage


def test_native_neon_research_cannot_dispatch_with_no_working_headroom(tmp_path):
    engine, client, state = runtime(tmp_path)
    client.fixed_count = 128000
    with pytest.raises(RequestCapacityError):
        engine._request(state, model=NEON, messages=state.messages, tools=[], tool_choice="auto", max_tokens=65536)
    with pytest.raises(RequestCapacityError):
        engine._reservation_bound_for(state, messages=state.messages, max_completion_tokens=65536, tool_choice="auto")
    assert not client.requests


@pytest.mark.parametrize("substrate,count_method", [
    ("v1", None), ("v0.2", "google-countTokens-v1"), ("v1", "google-countTokens-v1"),
])
@pytest.mark.parametrize("count,prompt,completion,valid", [
    (1000, 1000, 8, True), (1000, 1001, 8, True), (1000, 1100, 8, False),
    (1000, 129000, 1, False), (127999, 127999, 2, False), (127999, 128000, 1, False),
])
def test_native_forecast_enforces_receipt_count_and_working_window(tmp_path, substrate, count_method,
                                                                  count, prompt, completion, valid):
    from types import SimpleNamespace
    from organon.score.self_forecast import SeenPrivateScore, collect_forecast
    from test_self_forecast import _reply
    valid_forecast = {"quantiles": [-1, -0.5, 0, 0.5, 1], "p_skill_gt_zero": 0.5}
    requests = []
    def chat(**kwargs):
        requests.append(kwargs)
        return _reply(json.dumps(valid_forecast), model=NEON, usage=TokenUsage(prompt, completion, prompt + completion, {}))
    client = SimpleNamespace(count_rendered_prompt=lambda _: count, chat=chat)
    if count_method:
        client.prompt_count_method = count_method
    record = collect_forecast(client=client, director_id="director", model=NEON,
        history=[{"role": "user", "content": "Retained history."}], transcripts=TranscriptLogger(tmp_path),
        seen_score=SeenPrivateScore("director"), window=128000, max_tokens=65536,
        temperature=1, sampling={}, seed=1, substrate_version=substrate)
    assert len(requests) == 1
    assert requests[0]["max_tokens"] == min(65536, 128000 - count)
    assert (record["status"] == "valid") is valid
    assert record["forecast_account"]["spent_tokens"] == completion
    assert record["usage"]["declared_working_window_tokens"] == 128000
    assert record["usage"]["completion_tokens"] == completion
    assert "native_window_status" not in record["usage"]


@pytest.mark.parametrize("prompt,completion,valid", [(1100, 8, True), (129000, 1, False)])
def test_receipt_anchored_forecast_separates_schedule_from_native_usage(tmp_path, prompt, completion, valid):
    test_native_forecast_enforces_receipt_count_and_working_window(
        tmp_path, "v1", "google-receipt-anchored-v1", 2000, prompt, completion, valid)


@pytest.mark.parametrize("prompt,error", [(1100, None), (129000, RequestCapacityError)])
def test_receipt_anchored_research_still_settles_native_usage_and_checks_window(tmp_path, prompt, error):
    engine, client, state = runtime(tmp_path)
    client.prompt_count_method = "google-receipt-anchored-v1"
    state.rendered_prompt_tokens = 2000
    reservation = engine.inference_meter.reserve(agent_id="director", amount=Decimal(8),
                                                  metadata={"kind": "chat_upper_bound"})
    if error:
        with pytest.raises(error):
            engine._settle(state, reservation, response(NEON, prompt, 8))
    else:
        engine._settle(state, reservation, response(NEON, prompt, 8))
    assert engine.inference_meter.spent == 8
    assert engine.inference_meter.reserved == 0


def test_v1_forecast_cannot_use_provider_physical_window(tmp_path):
    from types import SimpleNamespace
    from organon.score.self_forecast import SeenPrivateScore, collect_forecast
    client = SimpleNamespace(count_rendered_prompt=lambda _: 128000,
                             chat=lambda **_: pytest.fail("over-context forecast dispatched"))
    record = collect_forecast(client=client, director_id="director", model=NEON,
        history=[{"role": "user", "content": "Retained history."}], transcripts=TranscriptLogger(tmp_path),
        seen_score=SeenPrivateScore("director"), window=1048576, max_tokens=65536,
        temperature=1, sampling={}, seed=1, substrate_version="v1")
    assert record["status"] == "request_error"
    assert record["working_context_tokens"] == 128000
    assert record["forecast_account"]["settlement"] == "not_dispatched"


def test_real_v1_campaign_collects_and_settles_forecast_account(tmp_path, monkeypatch):
    from organon.labos.isolated_compute import IsolatedCompute
    from test_campaign import _call, _tool_response
    from test_sealed_campaign import ScriptedEntrant, _run
    from test_v1_lifecycle import config
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    class Entrant(ScriptedEntrant):
        def context_length(self, model):
            return 128000
        def count_rendered_prompt(self, payload):
            return 10
        def chat(self, **kwargs):
            if kwargs["tool_choice"] == "none":
                self.forecast_received = True
                self.requests.append(kwargs)
                return response("loaded-test-model", 10, 5,
                                text='{"quantiles": [-1, -0.5, 0, 0.5, 1], "p_skill_gt_zero": 0.5}')
            return _tool_response(_call("declare_complete", {"summary": "done"}, 1))
    entrant = Entrant()
    result = _run(tmp_path, entrant, config(), 7101)
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    forecast = result.scorecard.telemetry["self_forecast"]
    assert entrant.forecast_received and forecast["status"] == "valid"
    assert forecast["forecast_account"] == {
        "starting_tokens": 12, "spent_tokens": 5, "remaining_tokens": 7,
        "reserved_tokens": 0, "settlement": "settled",
    }
    assert forecast["usage"]["declared_working_window_tokens"] == 128000
    assert forecast["research_credits_charged"] == 0
    assert result.scorecard.credits["spent"] == "0"


@pytest.mark.parametrize("post_tokens,expected", [(62_000, 0), (102_400, 1)])
def test_receipt_anchor_resets_only_after_committed_v1_compaction(tmp_path, post_tokens, expected):
    engine, client, state = runtime(tmp_path, post_tokens=post_tokens)
    resets = []
    def reset(*, reason):
        # At the reset boundary the new authored history is already installed.
        resets.append(reason)
        assert "Durable note." in str(state.messages)
        assert not any(row.get("role") == "tool" for row in state.messages)
    client.reset_prompt_count_anchor = reset
    result = engine.run_round()
    assert not result.failed
    assert resets == ["compaction"] * expected
    assert state.compactions == expected


def test_handoff_note_size_uses_native_count_without_resetting_receipt_anchor(tmp_path):
    engine, client, state = runtime(tmp_path)
    client.prompt_count_method = "google-receipt-anchored-v1"
    client.count_rendered_prompt = lambda _: pytest.fail("isolated note inherited conversation floor")
    client.reset_prompt_count_anchor = lambda **_: pytest.fail("note size reset the live anchor")
    client.count_native_rendered_prompt = lambda payload: len(payload["messages"][0]["content"]) + 10
    assert engine._v1_capped_handoff(state, "Durable note.") == "Durable note."
    assert engine._v1_capped_handoff(state, "x" * 7000) == "x" * 5990


def test_legacy_neon_keeps_physical_window_and_handoff_policy(tmp_path):
    engine, client, state = runtime(tmp_path, v1=False)
    assert engine.handoff_required_headroom == 65536
    assert engine._compaction_reasoning_extra() == {"reasoning": {"effort": "low"}}
    state.rendered_prompt_tokens = 1000
    reservation = engine.inference_meter.reserve(agent_id="director", amount=Decimal(1), metadata={})
    engine._settle(state, reservation, response(NEON, 129000, 1))
    client.fixed_count = 114000
    engine._request(state, model=NEON, messages=state.messages, tools=[], tool_choice="none", max_tokens=65536)
    assert client.requests[-1]["max_tokens"] == 65536
