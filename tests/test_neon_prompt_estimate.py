import copy
from dataclasses import replace
from decimal import Decimal
import json
from types import SimpleNamespace

import pytest

from organon.artifacts import TranscriptLogger
from organon.campaign import _neon_window_observations
from organon.labos import TokenUsage
from organon.labos.openrouter import OpenRouterClient, OpenRouterSettings
from organon.prompt_count import (
    NEON, NEON_PHYSICAL_WINDOW, NEON_PIN, PromptCountUnavailable,
    count_rendered_prompt, neon_prompt_bytes, neon_prompt_estimate,
)
from organon.score.self_forecast import SeenPrivateScore, collect_forecast
from test_agent_runtime import LargeToolResultClient, _thought_only_runtime
from test_self_forecast import VALID, _reply


SIGNED = [
    {"role": "assistant", "content": None,
     "tool_calls": [{"id": "left", "type": "function",
                     "function": {"name": "read", "arguments": '{"file":"Δ"}'},
                     "extra_content": {"google": {"thought_signature": "fixture"}}}],
     "reasoning_details": [{"type": "reasoning.encrypted", "data": "fixture"}]},
    {"role": "tool", "tool_call_id": "left", "content": "μm", "name": "read"},
]


def test_signed_wire_count_includes_each_prompt_field_and_never_calls_provider():
    settings = OpenRouterSettings(provider_only=(NEON_PIN,), allow_fallbacks=False,
                                  require_parameters=True, reasoning_effort="high", prompt_cache=False)
    client = OpenRouterClient(settings=settings, api_key="offline",
                              transport=lambda *a, **kw: pytest.fail("network request"))
    payload = {"model": NEON, "messages": copy.deepcopy(SIGNED), "tools": [], "tool_choice": "none",
               "seed": 12, "temperature": .9, "top_p": .8}
    expected = json.dumps({k: payload[k] for k in ("messages", "tools", "tool_choice")},
                          ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert neon_prompt_bytes(payload) == len(expected)
    assert client.count_rendered_prompt(payload) == (10 * len(expected) + 28) // 29
    assert payload["messages"] == SIGNED
    for mutate in [
        lambda p: p["messages"][0]["reasoning_details"][0].update(data="a" * 100),
        lambda p: p["messages"][0]["tool_calls"][0]["extra_content"]["google"].update(thought_signature="b" * 100),
        lambda p: p["messages"][1].update(content="δ" * 50),
        lambda p: p["tools"].append({"type": "function", "function": {"name": "read"}}),
    ]:
        changed = copy.deepcopy(payload)
        mutate(changed)
        assert client.count_rendered_prompt(changed) > client.count_rendered_prompt(payload)


@pytest.mark.parametrize("bad", [{"service_tier": "standard"}, {"reasoning": {"effort": "low"}},
                                 {"seed": 3}, {"provider": {"only": [NEON_PIN], "allow_fallbacks": True}},
                                 {"provider": {"only": ["other"], "allow_fallbacks": False}}])
def test_count_fails_closed_on_unqualified_route(bad):
    payload = {"model": NEON, "messages": SIGNED, "reasoning": {"effort": "high"},
               "provider": {"only": [NEON_PIN], "allow_fallbacks": False, "require_parameters": True}, **bad}
    with pytest.raises(PromptCountUnavailable):
        count_rendered_prompt(payload, backend="openrouter", base_url="https://openrouter.ai/api/v1")


@pytest.mark.parametrize("native,overflow", [(501, False), (NEON_PHYSICAL_WINDOW - 10, False),
                                             (NEON_PHYSICAL_WINDOW - 9, True)])
def test_native_work_is_settled_before_physical_check(tmp_path, native, overflow):
    class Client(LargeToolResultClient):
        def count_rendered_prompt(self, payload):
            return 100

        def chat(self, **kwargs):
            return replace(super().chat(**kwargs), usage=TokenUsage(native, 10, native + 10, {}))

    runtime = _thought_only_runtime(tmp_path, Client(), transport_ceiling=500)
    state = runtime.bootstrap_director("Begin.")
    state.model = NEON
    outcome = runtime.run_round()
    assert bool(outcome.failed) is overflow and state.capacity_failure is overflow
    assert runtime.meter.spent == Decimal(".010")
    assert outcome.tool_calls == int(not overflow)
    window = _neon_window_observations(tmp_path / "transcripts")
    assert window["observed_peak_native_research_prompt_tokens"] == native


def test_estimate_triggers_handoff_and_reserves_its_full_cap(tmp_path):
    class Client(LargeToolResultClient):
        def count_rendered_prompt(self, payload):
            return 995 if payload["tool_choice"] == "auto" else 1_050

    client = Client()
    runtime = _thought_only_runtime(tmp_path, client, transport_ceiling=500)
    state = runtime.bootstrap_director("Begin.")
    state.model = NEON
    assert runtime._reservation_bound(state) == Decimal(".005")
    # A five-token work reply and forty-token handoff both fit their reservations.
    chat = client.chat
    def reply(**kwargs):
        result = chat(**kwargs)
        if kwargs["tool_choice"] == "auto":
            return replace(result, usage=TokenUsage(100, 5, 105, {}))
        return result
    client.chat = reply
    result = runtime.run_round()
    assert not result.failed and result.tool_calls == 1
    assert [c["max_tokens"] for c in client.calls] == [5, 500]
    assert runtime.meter.spent == Decimal(".045")
    window = _neon_window_observations(tmp_path / "transcripts")
    assert window["observed_handoff_windows"][0]["native_prompt_tokens"] == 400
    assert window["observed_handoff_windows"][0]["estimated_prompt_tokens"] == 1050


@pytest.mark.parametrize("working", [10, 500])
def test_neon_forecast_retains_signed_history_and_actual_usage(tmp_path, working):
    def chat(**request):
        assert request["messages"][:-1] == SIGNED and request["tool_choice"] == "none"
        assert "tools" not in request and request["max_tokens"] == 64
        return _reply(json.dumps(VALID))
    result = collect_forecast(
        client=SimpleNamespace(count_rendered_prompt=neon_prompt_estimate, chat=chat),
        director_id="director", model=NEON, history=SIGNED, transcripts=TranscriptLogger(tmp_path),
        seen_score=SeenPrivateScore("director"), window=working, max_tokens=64, temperature=None,
        sampling={}, seed=1)
    assert result["status"] == "valid" and result["research_credits_charged"] == 0
    assert result["usage"]["billed_cost_usd"] == .06 and result["usage"]["native_window_status"] == "within"
    assert _neon_window_observations(tmp_path)["observed_peak_native_research_prompt_tokens"] is None
