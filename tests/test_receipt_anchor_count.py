from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
import json

import pytest

from organon.receipt_anchor_count import ReceiptAnchoredCounter


def wire(messages=None, **extra):
    return {"model": "google/gemini-4-neon", "messages": messages or [
        {"role": "system", "content": "A neutral system."},
        {"role": "user", "content": "Read a label."},
    ], "tools": [{"type": "function", "function": {"name": "read_label"}}],
            "tool_choice": "auto", **extra}


def assistant():
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "label_1", "type": "function", "function": {
            "name": "read_label", "arguments": '{"name":"cedar"}'}}],
        "reasoning_details": [{"type": "reasoning.encrypted", "id": "label_1",
                               "data": "opaque-signed-data.routing-envelope"}]}


def char_count(value):
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False))


def initialized(native=10, *, input_tokens=100, output_tokens=50):
    counter = ReceiptAnchoredCounter(lambda payload: native)
    prior, response = wire(), assistant()
    counter.observe_response(prior, input_tokens=input_tokens, output_tokens=output_tokens,
                             assistant_message=response, receipt_id="generation-1")
    return counter, prior, response


def test_initial_no_receipt_is_native_only_and_count_does_not_anchor():
    payload = wire()
    seen = []
    counter = ReceiptAnchoredCounter(lambda actual: seen.append(actual) or 83)
    assert counter(payload) == counter(payload) == 83
    assert seen == [payload, payload] and seen[0] is payload
    assert counter.anchor is None
    assert counter.last_estimate.mode == "native_only"
    assert counter.last_estimate.reset_reason == "initial_prompt"
    assert counter.last_estimate.receipt_tokens is None


def test_exact_append_uses_input_output_plus_rounded_new_content():
    counter, prior, response = initialized()
    tool = {"role": "tool", "tool_call_id": "label_1", "content": '{"label":"紫色"}'}
    request = wire([*prior["messages"], response, tool])
    chars = char_count(tool)
    expected = 150 + (2 * chars + 4) // 5
    assert counter(request) == expected
    assert counter(request) == expected  # speculative checks do not advance state
    assert counter.last_estimate.mode == "append"
    assert counter.last_estimate.appended_characters == chars
    assert counter.last_estimate.receipt_id == "generation-1"
    assert len(counter.last_estimate.receipt_request_sha256) == 64


def test_native_count_remains_a_floor():
    counter, prior, response = initialized(native=1000)
    assert counter(wire([*prior["messages"], response])) == 1000
    assert counter.last_estimate.receipt_tokens == 150


def test_no_assistant_response_available_conservatively_counts_it_again():
    counter = ReceiptAnchoredCounter(lambda _: 10)
    prior, response = wire(), assistant()
    counter.observe_response(prior, input_tokens=100, output_tokens=50)
    assert counter(wire([*prior["messages"], response])) == 150 + (2 * char_count(response) + 4) // 5


def test_tool_schema_change_counted_in_full_but_transport_metadata_ignored():
    counter, prior, response = initialized()
    request = wire([*prior["messages"], response], stream=True, stream_options={"include_usage": True},
                   provider={"max_price": {"prompt": 1.5}}, service_tier="flex", max_tokens=65536)
    assert counter(request) == 150
    request["tools"][0]["function"]["description"] = "Return a label."
    assert counter(request) == 150 + (2 * char_count(request["tools"]) + 4) // 5


def test_removed_prefix_content_never_subtracts_receipt_tokens():
    counter, prior, response = initialized()
    assert counter(wire(prior["messages"][:1])) == 150
    assert counter.last_estimate.mode == "changed_history"
    modified = deepcopy(prior["messages"])
    modified[0]["content"] = "Short."
    assert counter(wire(modified)) == 150 + (2 * sum(map(char_count, modified)) + 4) // 5


def test_compaction_rollback_retains_receipt_but_excludes_unsent_tool_result():
    counter, prior, response = initialized(input_tokens=115000, output_tokens=1000)
    huge_tool = {"role": "tool", "content": "x" * 20000, "tool_call_id": "label_1"}
    assert counter(wire([*prior["messages"], response, huge_tool])) > 122000
    handoff = {"role": "user", "content": "Write your handoff."}
    rollback = wire([*prior["messages"], handoff], tool_choice="none")
    estimate = counter(rollback)
    chars = char_count(handoff) + char_count("none")
    assert estimate == 116000 + (2 * chars + 4) // 5
    assert 128000 - estimate > 6000
    # Even an exact prior request cannot refund the latest response's output.
    counter.observe_response(prior, input_tokens=120000, output_tokens=4000, assistant_message=response)
    assert counter(rollback) > 122000


def test_explicit_completed_compaction_reset_starts_native_baseline():
    counter, _, _ = initialized(input_tokens=120000, output_tokens=4000)
    compacted = wire([{"role": "user", "content": "Authored handoff."}])
    assert counter(compacted) > 124000  # no implicit reset on replacement
    counter.reset(reason="compaction")
    assert counter(compacted) == 10
    assert counter.last_estimate.mode == "native_only"
    assert counter.last_estimate.reset_reason == "compaction"
    counter.observe_response(compacted, input_tokens=20, output_tokens=5)
    assert counter(compacted) == 25
    counter.reset(reason="new_draw")
    assert counter(compacted) == 10


def test_receipt_snapshots_are_immutable_and_signed_wire_is_unchanged():
    counter, prior, response = initialized()
    request = wire([*prior["messages"], response])
    before = deepcopy(request)
    assert counter(request) == 150
    assert request == before
    original_anchor = counter.anchor
    prior["messages"][0]["content"] = "Changed after receipt"
    response["reasoning_details"][0]["data"] = "Changed after receipt"
    assert original_anchor == counter.anchor
    assert "opaque-signed-data.routing-envelope" in original_anchor.messages[-1]
    with pytest.raises(FrozenInstanceError):
        original_anchor.output_tokens = 1
    # Scheduling telemetry holds hashes/counts, not copied conversation content.
    assert "opaque-signed-data" not in json.dumps(asdict(counter.last_estimate))


@pytest.mark.parametrize("field,value", [("input_tokens", None), ("input_tokens", True),
                                       ("input_tokens", 0), ("output_tokens", -1),
                                       ("output_tokens", 2.5)])
def test_missing_or_invalid_receipts_fail_without_replacing_anchor(field, value):
    counter, prior, _ = initialized()
    anchor = counter.anchor
    usage = {"input_tokens": 100, "output_tokens": 20, field: value}
    with pytest.raises(ValueError):
        counter.observe_response(prior, **usage)
    assert counter.anchor is anchor


@pytest.mark.parametrize("value", [None, 0, True, -1, 1.5])
def test_invalid_native_count_fails_closed(value):
    counter = ReceiptAnchoredCounter(lambda _: value)
    with pytest.raises(ValueError):
        counter(wire())


def test_invalid_reset_preserves_anchor():
    counter, _, _ = initialized()
    anchor = counter.anchor
    with pytest.raises(ValueError):
        counter.reset(reason="")
    assert counter.anchor is anchor
