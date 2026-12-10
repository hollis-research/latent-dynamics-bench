import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from organon import prompt_count as counts


def flash_requests():
    tool = {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo a word.",
            "parameters": {
                "type": "object",
                "properties": {"word": {"type": "string"}},
                "required": ["word"],
            },
        },
    }
    work = {
        "model": counts.FLASH41,
        "provider": {"only": ["deepinfra/fp8"], "allow_fallbacks": False},
        "messages": [
            {"role": "system", "content": "Transport check."},
            {"role": "user", "content": "Use echo."},
        ],
        "tools": [tool],
        "tool_choice": "auto",
    }
    tool_result = deepcopy(work)
    tool_result["messages"].extend(
        [
            {
                "role": "assistant",
                "reasoning": "look it up",
                "content": None,
                "tool_calls": [
                    {
                        "id": "id",
                        "type": "function",
                        "function": {"name": "echo", "arguments": '{"word":"blue"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "id", "content": "blue"},
        ]
    )
    handoff = deepcopy(tool_result)
    handoff["tool_choice"] = "none"
    handoff["reasoning"] = {"effort": "low"}
    handoff["messages"].append({"role": "user", "content": "Summarize."})
    no_tools = {
        "model": counts.FLASH41,
        "provider": work["provider"],
        "messages": work["messages"],
    }
    return [work, tool_result, handoff, no_tools]


def test_native_render_request_uses_same_history_and_tool_choice(monkeypatch):
    from websockets.sync import client

    seen = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def send(self, data):
            seen.append(json.loads(data))

        def recv(self, timeout):
            if "authVersion" in seen[-1]:
                return '{"success": true}'
            result = (
                {"formatted": "FULL RENDER"}
                if seen[-1]["callId"] == 1
                else {"tokenCount": 124}
            )
            return json.dumps(
                {"type": "rpcResult", "callId": seen[-1]["callId"], "result": result}
            )

    monkeypatch.setattr(client, "connect", lambda *args, **kwargs: Socket())
    payload = flash_requests()[2]
    payload["model"] = counts.INKLING
    original = deepcopy(payload)
    assert (
        counts.count_rendered_prompt(
            payload, backend="lmstudio", base_url="http://localhost:1234/v1"
        )
        == 124
    )
    assert original == payload
    render, count = seen[-2:]
    assert render["endpoint"] == "applyPromptTemplate"
    assert render["parameter"]["opts"] == {"toolDefinitions": []}
    history = render["parameter"]["history"]["messages"]
    assert history[2]["content"] == [
        {"type": "text", "text": "<|content_thinking|>look it up<|end_message|>"},
        {
            "type": "toolCallRequest",
            "toolCallRequest": {
                "type": "function",
                "id": "id",
                "name": "echo",
                "arguments": {"word": "blue"},
            },
        },
    ]
    assert history[3]["content"] == [
        {"type": "toolCallResult", "toolCallId": "id", "content": "blue"}
    ]
    assert count["endpoint"] == "countTokens"
    assert count["parameter"]["inputString"] == "FULL RENDER"


def test_unqualified_hosted_route_fails_before_count(monkeypatch):
    req = flash_requests()[0]
    monkeypatch.delenv("ORGANON_FLASH41_COUNT_RECEIPTS", raising=False)
    with pytest.raises(counts.PromptCountUnavailable, match="COUNT_RECEIPTS"):
        counts.count_rendered_prompt(req, backend="openrouter")
    req["provider"]["allow_fallbacks"] = True
    with pytest.raises(counts.PromptCountUnavailable, match="FP8 pin"):
        counts.count_rendered_prompt(req, backend="openrouter")


def test_hosted_qualification_replays_all_four_request_shapes(tmp_path, monkeypatch):
    requests = flash_requests()
    # Fixed test double isolates admission of real receipts from the optional encoder.
    monkeypatch.setattr(counts, "flash41_reference_count", lambda p: len(p["messages"]))
    rows = [
        {
            "request": req,
            "response": {
                "provider": "DeepInfra",
                "model": counts.FLASH41,
                "id": f"gen-{i}",
                "usage": {"prompt_tokens": len(req["messages"])},
            },
            "generation": {
                "id": f"gen-{i}",
                "provider_name": "DeepInfra",
                "model": counts.FLASH41 + "-20260910",
                "native_tokens_prompt": len(req["messages"]),
            },
        }
        for i, req in enumerate(requests)
    ]

    def use(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        monkeypatch.setenv("ORGANON_FLASH41_COUNT_RECEIPTS", str(path))

    use("missing", rows[:-1])
    with pytest.raises(counts.PromptCountUnavailable, match="handoff"):
        counts.count_rendered_prompt(requests[0], backend="openrouter")
    use("matching", rows)
    assert counts.count_rendered_prompt(requests[1], backend="openrouter") == 4
    rows[-1]["response"]["usage"]["prompt_tokens"] += 1
    rows[-1]["generation"]["native_tokens_prompt"] += 1
    use("mismatch", rows)
    with pytest.raises(counts.PromptCountUnavailable, match="disagrees"):
        counts.count_rendered_prompt(requests[0], backend="openrouter")


def test_creator_reference_counts():
    pytest.importorskip("deepseek_recipe")
    local = Path(
        os.getenv(
            "ORGANON_FLASH41_TOKENIZER",
            Path.home() / ".cache/organon/prompt-count/v41/tokenizer.json",
        )
    )
    if not local.is_file():
        pytest.skip(
            "creator tokenizer is installed only on hosted qualification machines"
        )
    assert [counts.flash41_reference_count(p) for p in flash_requests()[:3]] == [
        291,
        344,
        88,
    ]


@pytest.mark.skipif(
    not os.getenv("ORGANON_TEST_INKLING_URL"),
    reason="requires the loaded Inkling on LM Studio",
)
@pytest.mark.parametrize("probe", ["tool", "resume", "compaction"])
def test_recorded_inkling_usage_matches_native_template(probe):
    path = (
        Path(__file__).resolve().parents[1]
        / f"results/phase1-20261130/local/inkling-{probe}.json"
    )
    if not path.exists():
        pytest.skip("historical full wire receipt unavailable")
    record = json.loads(path.read_text())
    observed = counts.count_rendered_prompt(
        record["body"],
        backend="lmstudio",
        base_url=os.environ["ORGANON_TEST_INKLING_URL"],
    )
    assert observed == record["raw"]["usage"]["prompt_tokens"]


def test_vllm_rendered_native_ids():
    assert counts.rendered_token_ids_count({"token_ids": [0, 3, 999]}) == 3
    for invalid in (None, [], [True], [-1], "1,2,3"):
        with pytest.raises(counts.PromptCountUnavailable):
            counts.rendered_token_ids_count({"token_ids": invalid})


def test_router_schema_number_normalization_preserves_strings_and_fractions():
    schema = {"enum": [1.0, 0.01, -0.0, "1.0", None], "nested": {"minimum": -4.0}}
    normalized = counts._router_schema_numbers(schema)
    assert (
        json.dumps(normalized)
        == '{"enum": [1, 0.01, 0, "1.0", null], "nested": {"minimum": -4}}'
    )
    assert type(schema["enum"][0]) is float
    assert counts._router_schema_numbers({"maximum": 2**63 - 1}) == {
        "maximum": 9223372036854776000
    }
    with pytest.raises(counts.PromptCountUnavailable):
        counts._router_schema_numbers({"maximum": 2**53 + 1})


@pytest.mark.parametrize(
    ("lexeme", "expected"),
    [
        ("0.37907077243666804", 0.379070772436668),
        ("0.9183650665516219", 0.918365066551622),
        ("0.45642677447701197", 0.456426774477012),
        ("7285.8967410059995", 7285.896741006),
        ("3.802669125596159e-10", 3.8026691255961586e-10),
        ("-18446744073709551616.01", -1.8446744073709552e19),
        ("1e-310", 1e-310),
        ("5e-324", 5e-324),
        ("-0", -0.0),
        ("-1e-999999999999", -0.0),
    ],
)
def test_deepinfra_argument_float_matches_native_serde_json(lexeme, expected):
    # Values checked independently against the default Rust serde_json parser.
    assert counts._deepinfra_number(lexeme).hex() == expected.hex()


def test_deepinfra_argument_integer_and_raw_fallback():
    for n in [0, 42, 2**53 + 1, 2**64 - 1, -(2**63)]:
        result = counts._deepinfra_number(str(n))
        assert type(result) is int and result == n
    for raw in [
        "[0.9183650665516219]",
        '{"x":0.9183650665516219,',
        '{"x":0.9183650665516219,"y":NaN}',
        '{"x":"0.9183650665516219"}',
    ]:
        assert counts._deepinfra_arguments(raw) == raw
    with pytest.raises(counts.PromptCountUnavailable, match="Out-of-range"):
        counts._deepinfra_arguments('{"x":1e999999999999}')
    with pytest.raises(counts.PromptCountUnavailable, match="duplicate keys"):
        counts._deepinfra_arguments('{"x":0.9183650665516219,"x":2}')


def test_flash41_normalizes_only_pinned_assistant_arguments_once(monkeypatch):
    pytest.importorskip("deepseek_recipe")
    payload = flash_requests()[1]
    messages = payload["messages"]
    literal = "3.802669125596159e-10"
    raw = '{"nested":[{"x":3.802669125596159e-10,"string":"3.802669125596159e-10"}],"n":9007199254740993,"f":1.0}'
    messages[0]["content"] = messages[1]["content"] = literal
    messages[2]["content"] = messages[2]["reasoning"] = literal
    messages[2]["tool_calls"][0]["function"]["arguments"] = raw
    messages[3]["content"] = raw
    captures = []

    class Capture:
        def encode(self, conversation):
            system, user, assistant, tool = conversation.messages
            assert [
                system.content,
                user.content,
                assistant.content,
                assistant.reasoning_content,
                tool.content,
            ] == [literal] * 4 + [raw]
            captures.append(assistant.tool_calls[0].arguments)
            return [1]

    monkeypatch.setattr(counts, "_flash41_encoding", lambda location: Capture())
    wire = json.dumps(payload)
    for _ in range(2):
        counts.flash41_reference_count(payload)
        assert json.dumps(payload) == wire
    # The second serde parse of this number would yield 3.802669125596158e-10.
    expected = {
        "nested": [{"x": 3.8026691255961586e-10, "string": literal}],
        "n": 9007199254740993,
        "f": 1.0,
    }
    assert [json.loads(s) for s in captures] == [expected, expected]
    assert all(
        type(json.loads(s)["n"]) is int and type(json.loads(s)["f"]) is float
        for s in captures
    )
    payload["provider"]["only"] = ["unqualified"]
    counts.flash41_reference_count(payload)
    assert captures[-1] == raw


@pytest.mark.parametrize("escaped_arguments", [False, True])
def test_flash41_pinned_compute_bos_token_matches_round_93(escaped_arguments):
    pytest.importorskip("deepseek_recipe")
    local = Path(os.getenv("ORGANON_FLASH41_TOKENIZER", Path.home() / ".cache/organon/prompt-count/v41/tokenizer.json"))
    if not local.is_file():
        pytest.skip("requires the released Flash tokenizer")
    bos = "<｜begin▁of▁sentence｜>"
    trace = f"cos(q2{bos}\n*t)"
    payload = flash_requests()[1]
    assistant, tool = payload["messages"][-2:]
    tool["content"] = trace
    function = assistant["tool_calls"][0]["function"]
    function.update(name="compute", arguments=json.dumps({"expression": trace}, ensure_ascii=escaped_arguments))
    unpinned = deepcopy(payload)
    unpinned.pop("provider")
    unchanged = deepcopy(payload)
    # The neighboring newline changes the isolated-marker difference from 11
    # tokens to 10. The same literal in tool output stays ordinary.
    assert counts.flash41_reference_count(unpinned) - counts.flash41_reference_count(payload) == 10
    assert payload == unchanged
    function["name"] = "echo"
    unpinned["messages"] = payload["messages"]
    assert counts.flash41_reference_count(unpinned) == counts.flash41_reference_count(payload)


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_flash41_pinned_reasoning_bos_matches_round_74(field):
    pytest.importorskip("deepseek_recipe")
    local = Path(os.getenv("ORGANON_FLASH41_TOKENIZER", Path.home() / ".cache/organon/prompt-count/v41/tokenizer.json"))
    if not local.is_file():
        pytest.skip("requires the released Flash tokenizer")
    payload = flash_requests()[1]
    assistant, tool = payload["messages"][-2:]
    trace = "10 = <｜begin▁of▁sentence｜>. 300"
    assistant[field] = trace
    # Literal delimiters inside a tool result are not template syntax.
    tool["content"] = f"<think>{trace}</think>"
    unpinned = deepcopy(payload)
    unpinned.pop("provider")
    unchanged = deepcopy(payload)
    assert counts.flash41_reference_count(unpinned) - counts.flash41_reference_count(payload) == 9
    assert payload == unchanged
    assistant["tool_calls"][0]["function"].update(
        name="compute", arguments=json.dumps({"expression": "cos(q2<｜begin▁of▁sentence｜>\n*t)"})
    )
    unpinned["messages"] = payload["messages"]
    assert counts.flash41_reference_count(unpinned) - counts.flash41_reference_count(payload) == 19


def test_generation_record_must_match_release(tmp_path, monkeypatch):
    req = flash_requests()[0]
    path = tmp_path / "record.json"
    path.write_text(
        json.dumps(
            [
                {
                    "request": req,
                    "response": {
                        "provider": "DeepInfra",
                        "model": counts.FLASH41,
                        "id": "gen-1",
                    },
                    "generation": {
                        "model": counts.FLASH41 + "-1017",
                        "id": "gen-1",
                        "provider_name": "DeepInfra",
                    },
                }
            ]
        )
    )
    monkeypatch.setenv("ORGANON_FLASH41_COUNT_RECEIPTS", str(path))
    with pytest.raises(counts.PromptCountUnavailable, match="Sep-10"):
        counts.count_rendered_prompt(req, backend="openrouter")
