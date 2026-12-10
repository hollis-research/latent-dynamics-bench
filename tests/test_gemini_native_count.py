import base64
import copy
import json

import pytest

from organon.gemini_prompt_count import count_rendered_prompt, native_payload, native_signature


@pytest.mark.parametrize("include_format", [True, False])
def test_signature_envelope_preserves_original_wire_and_native_bytes(include_format):
    signature = base64.b64encode(b"opaque native signed bytes").decode()
    metadata = base64.b64encode(json.dumps({"endpoint_slug":
        "google/gemini-4-neon-20261118|google-ai-studio"}).encode()).decode()
    detail = {"type": "reasoning.encrypted", "id": "c", "format": "google-gemini-v1",
              "data": signature + "." + metadata}
    if not include_format:
        del detail["format"]
    wire = {"messages": [{"role": "assistant", "content": None,
        "tool_calls": [{"id": "c", "function": {"name": "echo", "arguments": "{}"}}],
        "reasoning_details": [detail]}]}
    original = copy.deepcopy(wire)
    assert native_payload(wire)["generateContentRequest"]["contents"][0]["parts"][0]["thoughtSignature"] == signature
    assert wire == original


@pytest.mark.parametrize("metadata", [{"endpoint_slug": "unknown"}, {}, {"endpoint_slug":
    "google/gemini-4-neon-20261118|google-ai-studio", "new": True}])
def test_unknown_signature_envelope_fails_closed(metadata):
    data = "c2lnbmVk." + base64.b64encode(json.dumps(metadata).encode()).decode()
    with pytest.raises(ValueError, match="unqualified Neon signature"):
        native_signature({"data": data, "format": "google-gemini-v1"})


def test_counter_covers_system_tools_and_function_results():
    wire = {"messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "input"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {
            "name": "read_file", "arguments": '{"path":"x"}'}}], "reasoning_details": [
                {"type": "reasoning.encrypted", "id": "c1", "data": "signature"}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true,"content":"data"}'}],
        "tools": [{"type": "function", "function": {"name": "read_file", "description": "read",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]}
    body = native_payload(wire)["generateContentRequest"]
    assert body["systemInstruction"]["parts"] == [{"text": "rules"}]
    assert body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"] == wire["tools"][0]["function"]["parameters"]
    assert body["contents"][1]["parts"][0] == {"functionCall": {"id": "c1", "name": "read_file", "args": {"path": "x"}},
                                               "thoughtSignature": "signature"}
    assert body["contents"][2]["parts"][0]["functionResponse"]["response"] == {"ok": True, "content": "data"}
    assert body["contents"][2]["parts"][0]["functionResponse"]["id"] == "c1"
    seen = []
    def native(body):
        seen.append(body)
        return {"totalTokens": 1234}
    assert count_rendered_prompt(wire, api_key="fixture", request=native) == 1234
    assert seen == [{"generateContentRequest": body}]


@pytest.mark.parametrize("count", [None, 0, -1, True, "123"])
def test_counter_rejects_missing_or_invalid_native_usage(count):
    with pytest.raises(RuntimeError, match="omitted totalTokens"):
        count_rendered_prompt({"messages": [{"role": "user", "content": "hello"}]}, api_key="fixture",
                              request=lambda _: {"totalTokens": count})


def test_counter_does_not_ignore_unmatched_signed_content():
    with pytest.raises(ValueError, match="matching function call"):
        native_payload({"messages": [{"role": "assistant", "content": "", "reasoning_details": [
            {"type": "reasoning.encrypted", "id": "missing", "data": "signature"}]}]})


def test_counter_rejects_non_text_and_server_tools():
    with pytest.raises(ValueError, match="text and function"):
        native_payload({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]})
    with pytest.raises(ValueError, match="client function"):
        native_payload({"messages": [], "tools": [{"type": "web_search"}]})
