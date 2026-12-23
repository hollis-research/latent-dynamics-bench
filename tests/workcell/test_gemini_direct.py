"""Unit tests for organon.labos.gemini_direct (GeminiDirectClient & GeminiDirectLedger)."""

from __future__ import annotations

from decimal import Decimal
import io
import json
from pathlib import Path
import time

import pytest

from organon.labos.gemini_direct import (
    PROVIDER_NAME,
    GeminiDirectClient,
    GeminiDirectHTTPError,
    GeminiDirectLedger,
    GeminiDirectSettings,
    GeminiDirectSpendLimitExceeded,
    _merge_gemini_part,
    _read_gemini_stream,
    _translate_messages,
    _translate_tools,
    compute_gemini_cost_breakdown,
)
from organon.labos.openrouter import HTTPResponse


class _FakeStreamResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read1(self, size: int = 16_384) -> bytes:
        return self._buf.read(size)


def test_gemini_cost_breakdown_flex_and_invariant10_tokens() -> None:
    usage = {
        "promptTokenCount": 100_000,
        "cachedContentTokenCount": 80_000,
        "candidatesTokenCount": 1_000,
        "thoughtsTokenCount": 4_000,
        "totalTokenCount": 105_000,
        "serviceTier": "flex",
    }
    bd = compute_gemini_cost_breakdown("gemini-4-helium", usage)
    assert bd["prompt_tokens"] == 100_000
    assert bd["cached_tokens"] == 80_000
    assert bd["uncached_prompt_tokens"] == 20_000
    assert bd["visible_output_tokens"] == 1_000
    assert bd["reasoning_tokens"] == 4_000
    assert bd["completion_tokens"] == 5_000
    assert bd["total_tokens"] == 105_000
    # 20k * 0.75/1M + 80k * 0.0375/1M + 5k * 3.75/1M = 0.015 + 0.003 + 0.01875 = 0.03675
    assert Decimal(bd["cost_usd_decimal"]) == Decimal("0.03675")


def test_gemini_sse_stream_merges_text_and_preserves_thought_signature() -> None:
    events = [
        {
            "modelVersion": "gemini-helium",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Step 1. ", "thought": True}],
                    },
                }
            ],
        },
        {
            "modelVersion": "gemini-helium",
            "candidates": [
                {
                    "index": 0,
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Step 2.", "thought": True},
                            {
                                "functionCall": {"name": "run_cmd", "args": {"cmd": "ls"}, "id": "call_abc"},
                                "thoughtSignature": "SIG_XYZ_123",
                            },
                            {"text": ""},
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 500,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 30,
                "totalTokenCount": 550,
                "serviceTier": "flex",
            },
        },
    ]
    sse_bytes = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode("utf-8")
    merged = _read_gemini_stream(_FakeStreamResponse(sse_bytes), deadline=time.monotonic() + 30.0)
    parts = merged["candidates"][0]["content"]["parts"]
    assert len(parts) == 2
    assert parts[0] == {"text": "Step 1. Step 2.", "thought": True}
    assert parts[1]["functionCall"]["id"] == "call_abc"
    assert parts[1]["thoughtSignature"] == "SIG_XYZ_123"


def test_gemini_client_roundtrip_preserves_thought_signature_and_tool_response(tmp_path: Path) -> None:
    captured_payloads: list[dict] = []

    def fake_transport(method: str, url: str, payload: dict, headers: dict, timeout: float) -> HTTPResponse:
        assert "x-goog-api-key" in headers
        assert "key=" not in url
        captured_payloads.append(payload)
        if len(captured_payloads) == 1:
            body = {
                "modelVersion": "gemini-helium",
                "responseId": "resp-1",
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Thinking...", "thought": True},
                                {
                                    "functionCall": {"name": "add", "args": {"a": 2, "b": 3}, "id": "call_1"},
                                    "thoughtSignature": "SIG_TURN1",
                                },
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "candidatesTokenCount": 15,
                    "thoughtsTokenCount": 25,
                    "totalTokenCount": 1040,
                    "serviceTier": "flex",
                },
            }
        else:
            body = {
                "modelVersion": "gemini-helium",
                "responseId": "resp-2",
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "Result is 5."}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1100,
                    "cachedContentTokenCount": 800,
                    "candidatesTokenCount": 10,
                    "thoughtsTokenCount": 5,
                    "totalTokenCount": 1115,
                    "serviceTier": "flex",
                },
            }
        return HTTPResponse(status=200, body=body, headers={})

    ledger = GeminiDirectLedger(tmp_path / "gemini.sqlite3", pool_limit_usd="10.00")
    client = GeminiDirectClient(
        api_key="test-secret-key",
        settings=GeminiDirectSettings(default_model="gemini-4-helium", service_tier="flex"),
        ledger=ledger,
        run_id="test-run-1",
        transport=fake_transport,
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two ints",
                "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "Be exact."},
        {"role": "user", "content": "Compute 2+3."},
    ]
    r1 = client.chat(model="gemini-4-helium", messages=msgs, tools=tools)
    assert r1.provider == PROVIDER_NAME
    assert r1.finish_reason == "tool_calls"
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0].name == "add"
    assert r1.usage is not None
    assert r1.usage.completion_tokens == 40
    assert r1.usage.reasoning_tokens == 25
    assert r1.message["gemini_parts"][1]["thoughtSignature"] == "SIG_TURN1"

    # Simulate JSON snapshot round-trip before Turn 2.
    msgs2 = json.loads(
        json.dumps(
            [
                *msgs,
                r1.message,
                {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"sum": 5})},
            ]
        )
    )
    r2 = client.chat(model="gemini-4-helium", messages=msgs2, tools=tools)
    assert r2.finish_reason == "stop"
    assert r2.content == "Result is 5."
    assert r2.usage is not None and r2.usage.cached_tokens == 800

    # Verify Turn 2 wire payload preserved thoughtSignature & mapped functionResponse.
    turn2_contents = captured_payloads[1]["contents"]
    assert turn2_contents[1]["role"] == "model"
    assert turn2_contents[1]["parts"][1]["thoughtSignature"] == "SIG_TURN1"
    assert turn2_contents[2]["role"] == "user"
    assert turn2_contents[2]["parts"][0]["functionResponse"]["name"] == "add"
    assert turn2_contents[2]["parts"][0]["functionResponse"]["id"] == "call_1"

    rec = ledger.reconcile_draw("test-run-1")
    assert rec["settled_attempts"] == 2
    assert rec["pending_attempts"] == 0
    assert rec["settled_cost_usd"] > 0


def test_gemini_compaction_thinking_override_and_safety_filter(tmp_path: Path) -> None:
    seen: list[dict] = []

    def fake_transport(method: str, url: str, payload: dict, headers: dict, timeout: float) -> HTTPResponse:
        seen.append(payload)
        return HTTPResponse(
            status=200,
            body={
                "modelVersion": "gemini-4-hydrogen",
                "promptFeedback": {"blockReason": "SAFETY"},
                "candidates": [],
                "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 0, "totalTokenCount": 500},
            },
            headers={},
        )

    client = GeminiDirectClient(
        api_key="test-key",
        settings=GeminiDirectSettings(default_model="gemini-4-hydrogen", service_tier="flex"),
        transport=fake_transport,
    )
    res = client.chat(
        model="gemini-4-hydrogen",
        messages=[{"role": "user", "content": "Summarize state"}],
        reasoning_override={"effort": "none"},
    )
    assert seen[0]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "LOW",
        "includeThoughts": False,
    }
    assert res.finish_reason == "content_filter"
    assert res.native_finish_reason == "SAFETY"
    assert "safety/content filter" in str(res.message.get("refusal") or "").lower()


def test_gemini_ledger_enforces_pool_limit(tmp_path: Path) -> None:
    ledger = GeminiDirectLedger(tmp_path / "tight.sqlite3", pool_limit_usd="0.01")
    with pytest.raises(GeminiDirectSpendLimitExceeded):
        ledger.reserve(run_id="r1", model="gemini-4-helium", service_tier="flex", amount_nanos=50_000_000)


def test_gemini_retries_transient_429(tmp_path: Path) -> None:
    calls = {"n": 0}
    waits: list[float] = []

    def fake_transport(method: str, url: str, payload: dict, headers: dict, timeout: float) -> HTTPResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            raise GeminiDirectHTTPError(429, url, '{"error":{"status":"RESOURCE_EXHAUSTED"}}', retry_after=1.5)
        return HTTPResponse(
            status=200,
            body={
                "modelVersion": "gemini-helium",
                "candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 5, "totalTokenCount": 105},
            },
            headers={},
        )

    client = GeminiDirectClient(
        api_key="test-key",
        settings=GeminiDirectSettings(default_model="gemini-4-helium", retries=2),
        transport=fake_transport,
        sleep=lambda s: waits.append(s),
    )
    res = client.chat(model="gemini-4-helium", messages=[{"role": "user", "content": "hi"}])
    assert res.content == "ok"
    assert calls["n"] == 2
    assert waits == [1.5]
