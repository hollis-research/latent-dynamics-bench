import copy
import json

import pytest

from organon.labos.openrouter import OpenRouterClient, OpenRouterSettings
from organon.prompt_count import (
    NEON,
    NEON_PIN,
    PromptCountUnavailable,
    count_rendered_prompt,
    neon_prompt_bytes,
)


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
