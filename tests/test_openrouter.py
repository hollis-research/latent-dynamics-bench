from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Event
from typing import Any, Mapping

import pytest

from organon.labos import (
    CachePolicy,
    CreditMeter,
    CreditPrices,
    LMStudioClient,
    LMStudioProtocolError,
    ModelDiscoveryError,
    OpenRouterClient,
    OpenRouterHTTPError,
    OpenRouterModel,
    OpenRouterProtocolError,
    OpenRouterSettings,
    OpenRouterSpendLimitExceeded,
    OpenRouterUsage,
    MEASURED_TOKENS_PER_CREDIT,
    WORST_OBSERVED_TOKENS_PER_CREDIT,
    estimate_campaign_cost_usd,
)
from organon.labos.openrouter import HTTPResponse
from organon.score import zero_dynamical_payload


CHARTER = "charter clause. " * 400  # comfortably over 1,024 estimated tokens
LONG_TURN = "observation detail. " * 400


def _catalogue() -> dict[str, Any]:
    return {
        "data": [
            {
                "id": "anthropic/claude-sonnet-4.6",
                "canonical_slug": "anthropic/claude-sonnet-4.6",
                "name": "Claude Sonnet 4.6",
                "context_length": 200_000,
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                },
                "pricing": {
                    "prompt": "0.000003",
                    "completion": "0.000015",
                    "input_cache_read": "0.0000003",
                    "input_cache_write": "0.00000375",
                },
                "top_provider": {"context_length": 200_000},
                "supported_parameters": ["tools", "seed", "temperature", "max_tokens"],
            },
            {
                "id": "deepseek/deepseek-chat",
                "name": "DeepSeek Chat",
                "context_length": 64_000,
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                },
                "pricing": {"prompt": "0.00000027", "completion": "0.0000011"},
                "top_provider": {"context_length": 64_000},
                "supported_parameters": ["tools", "seed"],
            },
            {
                "id": "vendor/free-model:free",
                "name": "Free Model",
                "context_length": 32_000,
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                },
                "pricing": {"prompt": "0", "completion": "0"},
                "top_provider": {"context_length": 32_000},
                "supported_parameters": ["seed"],
            },
            {
                "id": "vendor/image-only",
                "name": "Image Only",
                "context_length": 8_000,
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["image"],
                },
                "pricing": {"prompt": "0.000001", "completion": "0"},
                "top_provider": {},
                "supported_parameters": [],
            },
            {
                "id": "openrouter/auto",
                "name": "Auto Router",
                "context_length": 2_000_000,
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                },
                "pricing": {"prompt": "-1", "completion": "-1"},
                "top_provider": {},
                "supported_parameters": ["tools"],
            },
        ]
    }


def _completion(
    *,
    content: str = "acknowledged",
    prompt_tokens: int = 1_200,
    completion_tokens: int = 40,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    cost: float = 0.0042,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "gen-1",
        "model": "anthropic/claude-sonnet-4.6",
        "provider": "Anthropic",
        "choices": [
            {
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "native_finish_reason": "end_turn",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens,
                "cache_write_tokens": cache_write_tokens,
            },
            "completion_tokens_details": {"reasoning_tokens": 0},
            "cost": cost,
            "cost_details": {"upstream_inference_cost": 0},
        },
    }


class FakeTransport:
    """Records every request and replays scripted responses."""

    def __init__(
        self,
        *,
        completion: dict[str, Any] | None = None,
        response_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.completion = completion or _completion()
        self.response_headers = dict(response_headers or {})
        self.before_response: Any = None

    def __call__(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        headers: Mapping[str, str],
        timeout: float,
    ) -> HTTPResponse:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "payload": json.loads(json.dumps(payload)) if payload else None,
                "headers": dict(headers),
                "timeout": timeout,
            }
        )
        if url.endswith("/models"):
            return HTTPResponse(200, _catalogue(), {})
        if self.before_response is not None:
            self.before_response()
        return HTTPResponse(200, self.completion, dict(self.response_headers))

    @property
    def chat_calls(self) -> list[dict[str, Any]]:
        return [call for call in self.calls if call["url"].endswith("/chat/completions")]


def _client(transport: FakeTransport, **settings: Any) -> OpenRouterClient:
    base = {"response_cache": False, "sticky_sessions": False}
    base.update(settings)
    return OpenRouterClient(
        api_key="test-key",
        settings=OpenRouterSettings(**base),
        transport=transport,
        sleep=lambda _: None,
    )


def _messages(*, turns: int = 1, long_turn: bool = False) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": CHARTER}]
    for index in range(turns):
        messages.append(
            {
                "role": "user",
                "content": (LONG_TURN if long_turn else f"turn {index}"),
            }
        )
        messages.append({"role": "assistant", "content": f"reply {index}"})
    messages.append({"role": "user", "content": "continue"})
    return messages


def _texts(messages: list[Mapping[str, Any]]) -> list[str]:
    out = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            out.append("".join(part.get("text", "") for part in content))
        else:
            out.append("")
    return out


def _marked_indices(payload: Mapping[str, Any], key: str = "cache_control") -> list[int]:
    marked = []
    for index, message in enumerate(payload["messages"]):
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and key in part for part in content
        ):
            marked.append(index)
    return marked


# --------------------------------------------------------------------------- #
# Discovery and pricing
# --------------------------------------------------------------------------- #


def test_catalogue_parsing_normalises_prices_and_capabilities() -> None:
    client = _client(FakeTransport())
    models = client.discover_models()
    by_id = {model.id: model for model in models}

    sonnet = by_id["anthropic/claude-sonnet-4.6"]
    assert isinstance(sonnet, OpenRouterModel)
    assert sonnet.prompt_usd_per_million == pytest.approx(3.0)
    assert sonnet.completion_usd_per_million == pytest.approx(15.0)
    assert sonnet.cache_read_usd_per_million == pytest.approx(0.3)
    assert sonnet.cache_write_usd_per_million == pytest.approx(3.75)
    assert sonnet.chat_capable and sonnet.supports_tools and sonnet.supports_seed
    assert not sonnet.is_free

    assert by_id["vendor/free-model:free"].is_free
    assert not by_id["vendor/free-model:free"].supports_tools
    # An unpriced entry such as the auto-router is unknown, not free; calling it
    # free would recommend a model of unbounded cost under --free-only.
    router = by_id["openrouter/auto"]
    assert router.prompt_usd_per_million is None and not router.is_free
    # An image-only endpoint cannot run a text campaign.
    assert not by_id["vendor/image-only"].chat_capable


def test_discovery_is_cached_until_refreshed() -> None:
    transport = FakeTransport()
    client = _client(transport)
    client.discover_models()
    client.discover_models()
    assert len([call for call in transport.calls if call["url"].endswith("/models")]) == 1
    client.discover_models(refresh=True)
    assert len([call for call in transport.calls if call["url"].endswith("/models")]) == 2


def test_context_length_is_capped_so_entrants_share_one_budget() -> None:
    capped = _client(FakeTransport(), context_cap=8_192)
    assert capped.context_length("anthropic/claude-sonnet-4.6") == 8_192
    # An unknown model still falls back rather than failing a campaign.
    assert capped.context_length("vendor/unknown") == 8_192

    uncapped = _client(FakeTransport(), context_cap=None)
    assert uncapped.context_length("anthropic/claude-sonnet-4.6") == 200_000
    assert uncapped.context_length("deepseek/deepseek-chat") == 64_000


def test_first_chat_model_requires_an_explicit_entrant() -> None:
    client = _client(FakeTransport())
    with pytest.raises(ModelDiscoveryError, match="no implicit default"):
        client.first_chat_model()

    configured = _client(FakeTransport(), default_model="anthropic/claude-sonnet-4.6")
    assert configured.first_chat_model().id == "anthropic/claude-sonnet-4.6"

    missing = _client(FakeTransport(), default_model="vendor/nope")
    with pytest.raises(ModelDiscoveryError, match="not in the OpenRouter catalogue"):
        missing.first_chat_model()

    not_chat = _client(FakeTransport(), default_model="vendor/image-only")
    with pytest.raises(ModelDiscoveryError, match="not chat-capable"):
        not_chat.first_chat_model()


def test_missing_api_key_is_rejected(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(Exception, match="OpenRouter API key"):
        OpenRouterClient(transport=FakeTransport())


# --------------------------------------------------------------------------- #
# Chat contract
# --------------------------------------------------------------------------- #


def test_chat_returns_usage_cost_and_tool_calls() -> None:
    transport = FakeTransport(
        completion=_completion(
            content=None,
            cached_tokens=900,
            cache_write_tokens=100,
            tool_calls=[
                {
                    "id": "call-1",
                    "function": {
                        "name": "run_experiment",
                        "arguments": '{"steps": 8}',
                    },
                }
            ],
        )
    )
    client = _client(transport)
    result = client.chat(
        model="anthropic/claude-sonnet-4.6",
        messages=_messages(),
        tools=[{"type": "function", "function": {"name": "run_experiment"}}],
        tool_choice="auto",
        max_tokens=768,
        temperature=0.0,
        seed=17,
    )

    assert result.finish_reason == "tool_calls"
    assert result.native_finish_reason == "end_turn"
    assert result.provider == "Anthropic"
    assert result.cache_origin == "upstream" and result.billed
    assert [call.name for call in result.tool_calls] == ["run_experiment"]
    assert result.tool_calls[0].arguments == {"steps": 8}

    usage = result.usage
    assert isinstance(usage, OpenRouterUsage)
    assert usage.total_tokens == 1_240
    assert usage.cached_tokens == 900
    assert usage.cache_write_tokens == 100
    assert usage.uncached_prompt_tokens == 300
    assert usage.cost_usd == pytest.approx(0.0042)

    sent = transport.chat_calls[0]["payload"]
    assert sent["temperature"] == 0.0 and sent["max_tokens"] == 768
    assert sent["tool_choice"] == "auto"
    # A seed is a routing constraint: with require_parameters it excludes every
    # endpoint that does not implement it, so it stays off the wire by default.
    assert "seed" not in sent

    seeded = FakeTransport(completion=transport.completion)
    _client(seeded, sampling_seed=True).chat(
        model="anthropic/claude-sonnet-4.6",
        messages=_messages(),
        seed=17,
    )
    assert seeded.chat_calls[0]["payload"]["seed"] == 17


def test_chat_charges_the_credit_meter_and_guards_metering_inputs() -> None:
    transport = FakeTransport()
    client = _client(transport)
    meter = CreditMeter(
        Decimal("2000"),
        CreditPrices(
            token_per_1k=Decimal("1"),
            experiment_run=Decimal("20"),
            instrument_build=Decimal("50"),
        ),
    )
    client.chat(
        model="anthropic/claude-sonnet-4.6",
        messages=_messages(),
        credit_meter=meter,
        agent_id="director",
    )
    assert meter.spent == Decimal("0.040")

    with pytest.raises(ValueError, match="agent_id is required"):
        client.chat(
            model="anthropic/claude-sonnet-4.6",
            messages=_messages(),
            credit_meter=meter,
        )


def test_direct_meter_and_cost_report_preserve_reasoning_split() -> None:
    reply = _completion(cost=0.07)
    client = _client(FakeTransport(completion=reply))
    meter = CreditMeter(100)
    for turn, reasoning in enumerate([None, 0, 23]):
        if reasoning is None:
            del reply["usage"]["completion_tokens_details"]
            del reply["usage"]["completion_tokens"]  # Recoverable from prompt and total.
        else:
            reply["usage"]["completion_tokens_details"] = {"reasoning_tokens": reasoning}
            reply["usage"]["completion_tokens"] = 40
        result = client.chat(
            model=reply["model"], messages=_messages(), seed=turn,
            credit_meter=meter, agent_id="director",
        )
        assert result.usage.reasoning_tokens == reasoning
        assert result.usage.billable_completion_tokens == 40
        assert meter.charges[-1].metadata["billed_tokens"] == 40
        assert meter.charges[-1].metadata["reasoning_tokens"] == reasoning
    report = client.cost_report()
    assert report["completion_tokens"] == 120
    assert report["reasoning_tokens"] == 23
    assert report["unattributed_completion_tokens"] == 40
    assert report["requests_without_reasoning_split"] == 1
    assert report["cost_usd"] == pytest.approx(0.21)


def test_metered_chat_rejects_total_without_output_breakdown() -> None:
    reply = _completion()
    reply["usage"] = {"total_tokens": 200}
    meter = CreditMeter(100)
    with pytest.raises(OpenRouterProtocolError, match="completion usage"):
        _client(FakeTransport(completion=reply)).chat(
            model=reply["model"], messages=_messages(), credit_meter=meter, agent_id="director",
            require_usage=False,
        )
    assert meter.spent == 0


@pytest.mark.parametrize("backend", ["openrouter", "local"])
@pytest.mark.parametrize("usage", [
    {"prompt_tokens": 20, "total_tokens": 10},
    {"completion_tokens": 20, "total_tokens": 10},
    {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 9},
    {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 11},
])
def test_metered_transports_reject_contradictory_usage(backend, usage) -> None:
    reply = _completion()
    reply["usage"] = usage
    meter = CreditMeter(100)
    if backend == "openrouter":
        client = _client(FakeTransport(completion=reply))
        error = OpenRouterProtocolError
    else:
        client = LMStudioClient(transport=lambda *args: reply)
        error = LMStudioProtocolError
    with pytest.raises(error, match="total_tokens"):
        client.chat(model=reply["model"], messages=_messages(), credit_meter=meter, agent_id="director")
    assert meter.charges == ()


@pytest.mark.parametrize("partial", [
    {"prompt_tokens": 9, "total_tokens": 10},
    {"completion_tokens": 1, "total_tokens": 10},
    {"prompt_tokens": 9, "completion_tokens": 1},
])
def test_partial_provider_receipts_recover_exact_components(partial) -> None:
    parsed = OpenRouterUsage.from_payload(partial)
    assert (parsed.prompt_tokens, parsed.completion_tokens, parsed.total_tokens) == (9, 1, 10)


def test_body_level_errors_are_raised_even_on_http_200() -> None:
    class ErrorTransport(FakeTransport):
        def __call__(self, method, url, payload, headers, timeout):  # type: ignore[override]
            if url.endswith("/models"):
                return HTTPResponse(200, _catalogue(), {})
            return HTTPResponse(
                200, {"error": {"code": 402, "message": "insufficient credits"}}, {}
            )

    client = _client(ErrorTransport())
    with pytest.raises(OpenRouterHTTPError, match="insufficient credits"):
        client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())


def test_retry_after_handles_http_dates_and_ignores_nonfinite_delays(monkeypatch):
    from organon.labos import openrouter

    monkeypatch.setattr(openrouter.time, "time", lambda: 1700000000)
    assert openrouter._retry_after_seconds({"retry-after": "Tue, 14 Nov 2023 22:13:27 GMT"}) == 7.0
    assert openrouter._retry_after_seconds({"retry-after": "Tue, 14 Nov 2023 22:13:19 GMT"}) == 0.0
    for raw in ("inf", "nan", "-1", "invalid"):
        assert openrouter._retry_after_seconds({"retry-after": raw}) is None


def test_rate_limits_are_retried_and_honour_retry_after() -> None:
    delays: list[float] = []
    attempts = {"count": 0}

    class FlakyTransport(FakeTransport):
        def __call__(self, method, url, payload, headers, timeout):  # type: ignore[override]
            if url.endswith("/models"):
                return HTTPResponse(200, _catalogue(), {})
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise OpenRouterHTTPError(429, url, "slow down", retry_after=2.5)
            return HTTPResponse(200, self.completion, {})

    client = OpenRouterClient(
        api_key="test-key",
        settings=OpenRouterSettings(response_cache=False, sticky_sessions=False),
        transport=FlakyTransport(),
        sleep=delays.append,
    )
    result = client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())
    assert result.finish_reason == "stop"
    assert delays == [2.5]
    assert client.cost_report()["retries"] == 1


def test_non_retryable_status_fails_immediately() -> None:
    class ForbiddenTransport(FakeTransport):
        def __call__(self, method, url, payload, headers, timeout):  # type: ignore[override]
            if url.endswith("/models"):
                return HTTPResponse(200, _catalogue(), {})
            raise OpenRouterHTTPError(403, url, "forbidden")

    client = _client(ForbiddenTransport())
    with pytest.raises(OpenRouterHTTPError, match="403"):
        client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())


def test_incomplete_successful_post_is_not_retried_without_phase_ledger(monkeypatch):
    from http.client import IncompleteRead
    from unittest.mock import MagicMock

    response = MagicMock()
    response.status = 200
    response.headers = {"X-Generation-ID": "gen-incomplete"}
    response.__enter__.return_value = response
    response.read.side_effect = IncompleteRead(b'{"choices":')
    opener = MagicMock()
    opener.open.return_value = response
    monkeypatch.setattr("urllib.request.build_opener", lambda *handlers: opener)
    client = OpenRouterClient(api_key="fixture", sleep=lambda _: None)
    with pytest.raises(OpenRouterProtocolError, match="response body"):
        client._request("POST", client.base_url + "/chat/completions", {}, retries=2)
    assert opener.open.call_count == 1


# --------------------------------------------------------------------------- #
# Prompt caching
# --------------------------------------------------------------------------- #


def test_charter_prefix_is_marked_without_altering_visible_text() -> None:
    transport = FakeTransport()
    client = _client(transport)
    messages = _messages()
    client.chat(model="anthropic/claude-sonnet-4.6", messages=messages)

    sent = transport.chat_calls[0]["payload"]
    assert _marked_indices(sent) == [0]
    # Annotation promotes a string body to a content array; the text is identical.
    assert _texts(sent["messages"]) == _texts(messages)


def test_short_prefixes_are_not_marked() -> None:
    transport = FakeTransport()
    client = _client(transport)
    client.chat(
        model="anthropic/claude-sonnet-4.6",
        messages=[
            {"role": "system", "content": "short charter"},
            {"role": "user", "content": "hello"},
        ],
    )
    sent = transport.chat_calls[0]["payload"]
    assert _marked_indices(sent) == []
    assert all(isinstance(m["content"], str) for m in sent["messages"])


def test_implicit_cache_providers_are_left_alone() -> None:
    transport = FakeTransport()
    client = _client(transport)
    client.chat(model="deepseek/deepseek-chat", messages=_messages())
    sent = transport.chat_calls[0]["payload"]
    assert _marked_indices(sent) == []
    assert "prompt_cache_options" not in sent


def test_openai_family_uses_breakpoint_syntax() -> None:
    transport = FakeTransport()
    client = _client(transport)
    client.chat(model="openai/gpt-5.6", messages=_messages())
    sent = transport.chat_calls[0]["payload"]
    assert _marked_indices(sent, "prompt_cache_breakpoint") == [0]
    assert sent["prompt_cache_options"] == {"mode": "explicit"}


def test_cache_ttl_is_forwarded_when_configured() -> None:
    transport = FakeTransport()
    client = OpenRouterClient(
        api_key="test-key",
        settings=OpenRouterSettings(response_cache=False, sticky_sessions=False),
        cache_policy=CachePolicy(ttl="1h"),
        transport=transport,
        sleep=lambda _: None,
    )
    client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())
    system = transport.chat_calls[0]["payload"]["messages"][0]
    assert system["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_rolling_breakpoint_waits_for_enough_new_text_then_is_reused() -> None:
    transport = FakeTransport()
    client = _client(transport)
    model = "anthropic/claude-sonnet-4.6"

    # A small turn does not justify paying a second cache write.
    client.chat(model=model, messages=_messages(turns=1))
    assert _marked_indices(transport.chat_calls[0]["payload"]) == [0]

    # A turn large enough to clear the provider minimum earns a new breakpoint.
    grown = _messages(turns=1, long_turn=True)
    client.chat(model=model, messages=grown)
    assert _marked_indices(transport.chat_calls[1]["payload"]) == [0, 2]

    # The next request re-marks that same prefix: a pure read, not a new write.
    extended = grown + [
        {"role": "assistant", "content": "short"},
        {"role": "user", "content": "next"},
    ]
    client.chat(model=model, messages=extended)
    assert _marked_indices(transport.chat_calls[2]["payload"]) == [0, 2]


def test_breakpoint_count_is_bounded() -> None:
    transport = FakeTransport()
    client = OpenRouterClient(
        api_key="test-key",
        settings=OpenRouterSettings(response_cache=False, sticky_sessions=False),
        cache_policy=CachePolicy(max_breakpoints=2),
        transport=transport,
        sleep=lambda _: None,
    )
    model = "anthropic/claude-sonnet-4.6"
    messages = [{"role": "system", "content": CHARTER}]
    for index in range(6):
        messages.append({"role": "user", "content": LONG_TURN})
        messages.append({"role": "assistant", "content": f"reply {index}"})
        client.chat(model=model, messages=list(messages))
    for call in transport.chat_calls:
        assert len(_marked_indices(call["payload"])) <= 2


def test_prompt_cache_can_be_disabled() -> None:
    transport = FakeTransport()
    client = _client(transport, prompt_cache=False)
    client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())
    assert _marked_indices(transport.chat_calls[0]["payload"]) == []


# --------------------------------------------------------------------------- #
# Response caching, local cache, deduplication
# --------------------------------------------------------------------------- #


def test_response_cache_headers_are_sent_and_status_recorded() -> None:
    transport = FakeTransport(response_headers={"x-openrouter-cache-status": "HIT"})
    client = _client(transport, response_cache=True, response_cache_ttl_seconds=3_600)
    result = client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())
    headers = transport.chat_calls[0]["headers"]
    assert headers["X-OpenRouter-Cache"] == "true"
    assert headers["X-OpenRouter-Cache-TTL"] == "3600"
    assert result.response_cache_status == "HIT"
    report = client.cost_report()
    assert report["response_cache_hits"] == 1
    # A response-cache hit is billed at zero, so it counts entirely as savings.
    assert report["cost_usd"] == 0.0
    assert report["avoided_usd"] > 0


def test_local_cache_replays_identical_requests_at_zero_cost(tmp_path) -> None:
    transport = FakeTransport()
    client = _client(transport, local_cache_dir=str(tmp_path / "cache"))
    meter = CreditMeter(
        Decimal("2000"),
        CreditPrices(
            token_per_1k=Decimal("1"),
            experiment_run=Decimal("20"),
            instrument_build=Decimal("50"),
        ),
    )
    request = dict(
        model="anthropic/claude-sonnet-4.6",
        messages=_messages(),
        seed=7,
        temperature=0.0,
    )
    first = client.chat(**request, credit_meter=meter, agent_id="director")
    second = client.chat(**request, credit_meter=meter, agent_id="director")

    assert len(transport.chat_calls) == 1
    assert first.cache_origin == "upstream" and second.cache_origin == "local_cache"
    assert second.content == first.content
    # Harness credit accounting is unchanged by the replay, so a cached rerun
    # produces the same campaign economics as a fresh one.
    assert meter.spent == Decimal("0.080")
    report = client.cost_report()
    assert report["requests"] == 2 and report["upstream_requests"] == 1
    assert report["local_cache_hits"] == 1
    assert report["cost_usd"] == pytest.approx(0.0042)

    # A different seed is a different request and must reach upstream.
    client.chat(**{**request, "seed": 8})
    assert len(transport.chat_calls) == 2


def test_local_cache_survives_a_new_client_instance(tmp_path) -> None:
    directory = str(tmp_path / "cache")
    first_transport = FakeTransport()
    _client(first_transport, local_cache_dir=directory).chat(
        model="anthropic/claude-sonnet-4.6", messages=_messages(), seed=3
    )
    second_transport = FakeTransport()
    result = _client(second_transport, local_cache_dir=directory).chat(
        model="anthropic/claude-sonnet-4.6", messages=_messages(), seed=3
    )
    assert second_transport.chat_calls == []
    assert result.cache_origin == "local_cache"


def test_cache_key_ignores_breakpoint_placement(tmp_path) -> None:
    """Changing cache policy must not invalidate stored answers."""

    directory = str(tmp_path / "cache")
    _client(FakeTransport(), local_cache_dir=directory).chat(
        model="anthropic/claude-sonnet-4.6", messages=_messages(), seed=5
    )
    transport = FakeTransport()
    result = _client(
        transport, local_cache_dir=directory, prompt_cache=False
    ).chat(model="anthropic/claude-sonnet-4.6", messages=_messages(), seed=5)
    assert transport.chat_calls == []
    assert result.cache_origin == "local_cache"


def test_concurrent_identical_requests_collapse_to_one_upstream_call() -> None:
    released = Event()
    transport = FakeTransport()
    transport.before_response = released.wait
    client = _client(transport)
    client.discover_models()

    def call() -> Any:
        return client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())

    with ThreadPoolExecutor(max_workers=4) as pool:
        owner = pool.submit(call)
        # Hold the upstream call open until the duplicates have all arrived, so
        # the assertion measures deduplication rather than thread scheduling.
        while not client._inflight:
            time.sleep(0.001)
        pending = next(iter(client._inflight.values()))
        waiting: list[int] = []
        original_wait = pending.event.wait

        def counting_wait(*args: Any, **kwargs: Any) -> Any:
            waiting.append(1)
            return original_wait(*args, **kwargs)

        pending.event.wait = counting_wait  # type: ignore[method-assign]
        duplicates = [pool.submit(call) for _ in range(3)]
        while len(waiting) < 3:
            time.sleep(0.001)
        released.set()
        results = [owner.result()] + [future.result() for future in duplicates]

    assert len(transport.chat_calls) == 1
    origins = sorted(result.cache_origin for result in results)
    assert origins.count("upstream") == 1
    assert origins.count("inflight_dedupe") == 3
    assert client.cost_report()["cost_usd"] == pytest.approx(0.0042)


def test_inflight_failures_propagate_to_every_waiter() -> None:
    released = Event()

    class FailingTransport(FakeTransport):
        def __call__(self, method, url, payload, headers, timeout):  # type: ignore[override]
            if url.endswith("/models"):
                return HTTPResponse(200, _catalogue(), {})
            released.wait()
            raise OpenRouterHTTPError(403, url, "forbidden")

    client = _client(FailingTransport())

    def call() -> Any:
        return client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(call) for _ in range(3)]
        released.set()
        for future in futures:
            with pytest.raises(OpenRouterHTTPError):
                future.result()

    # The failed digest must not be left behind blocking later attempts.
    with pytest.raises(OpenRouterHTTPError):
        call()


# --------------------------------------------------------------------------- #
# Routing, spend control, batching
# --------------------------------------------------------------------------- #


def test_provider_preferences_require_parameters_by_default() -> None:
    transport = FakeTransport()
    client = _client(transport)
    client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())
    assert transport.chat_calls[0]["payload"]["provider"] == {
        "require_parameters": True
    }


@pytest.mark.parametrize("effort,expected", [("high", {"effort": "high"}), ("provider", None)])
def test_campaign_reasoning_policy_covers_work_and_handoff(effort, expected):
    transport = FakeTransport()
    client = _client(transport, reasoning_effort=effort)
    for legacy in ({}, {"reasoning": {"effort": "low", "max_tokens": 16384}}):
        client.chat(model="google/gemini-4-neon", messages=_messages(),
                    max_tokens=64000, temperature=1.0, extra={**legacy, "top_p": 0.95})
        wire = transport.chat_calls[-1]["payload"]
        assert wire["messages"] == _messages()
        assert "temperature" not in wire and "top_p" not in wire
        assert wire.get("reasoning") == expected
        assert wire["max_tokens"] == 64000

def test_provider_pinning_and_price_ceilings_are_forwarded() -> None:
    transport = FakeTransport()
    client = _client(
        transport,
        provider_order=("anthropic",),
        allow_fallbacks=False,
        provider_sort="price",
        max_price_prompt=4.0,
        max_price_completion=20.0,
        data_collection="deny",
    )
    client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())
    provider = transport.chat_calls[0]["payload"]["provider"]
    assert provider["order"] == ["anthropic"]
    assert provider["allow_fallbacks"] is False
    assert provider["sort"] == "price"
    assert provider["data_collection"] == "deny"
    assert provider["max_price"] == {"prompt": 4.0, "completion": 20.0}


def test_sticky_session_header_is_stable_per_conversation() -> None:
    transport = FakeTransport()
    client = _client(transport, sticky_sessions=True)
    model = "anthropic/claude-sonnet-4.6"
    client.chat(model=model, messages=_messages(turns=1))
    client.chat(model=model, messages=_messages(turns=2))
    client.chat(model=model, messages=[{"role": "system", "content": "other charter"}])
    sessions = [call["headers"]["x-session-id"] for call in transport.chat_calls]
    assert sessions[0] == sessions[1] != sessions[2]


def test_spend_limit_refuses_further_requests() -> None:
    transport = FakeTransport(completion=_completion(cost=0.6))
    client = _client(transport, max_spend_usd=1.0)
    client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages(), seed=1)
    client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages(), seed=2)
    with pytest.raises(OpenRouterSpendLimitExceeded, match=r"\$1.2000 of \$1.0000"):
        client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages(), seed=3)


def test_chat_many_runs_concurrently_and_captures_per_request_errors() -> None:
    class SelectiveTransport(FakeTransport):
        def __call__(self, method, url, payload, headers, timeout):  # type: ignore[override]
            if url.endswith("/models"):
                return HTTPResponse(200, _catalogue(), {})
            if payload and payload.get("seed") == 2:
                raise OpenRouterHTTPError(403, url, "forbidden")
            return HTTPResponse(200, self.completion, {})

    client = _client(SelectiveTransport(), sampling_seed=True)
    results = client.chat_many(
        [
            {"model": "anthropic/claude-sonnet-4.6", "messages": _messages(), "seed": s}
            for s in (1, 2, 3)
        ],
        concurrency=3,
    )
    assert results[0].cache_origin == "upstream"
    assert isinstance(results[1], OpenRouterHTTPError)
    assert results[2].cache_origin == "upstream"

    with pytest.raises(OpenRouterHTTPError):
        client.chat_many(
            [{"model": "anthropic/claude-sonnet-4.6", "messages": _messages(), "seed": 2}],
            concurrency=1,
            raise_on_error=True,
        )


def test_cache_savings_are_attributed_to_the_cached_prompt_tokens() -> None:
    transport = FakeTransport(
        completion=_completion(prompt_tokens=10_000, cached_tokens=9_000, cost=0.01)
    )
    client = _client(transport)
    client.chat(model="anthropic/claude-sonnet-4.6", messages=_messages())
    report = client.cost_report()
    # 9,000 tokens read at $0.30/1M instead of $3.00/1M.
    assert report["avoided_usd"] == pytest.approx(9_000 * (3.0 - 0.3) / 1_000_000)
    assert report["cache_hit_rate"] == pytest.approx(0.9)
    assert report["cost_usd_without_caching"] == pytest.approx(0.01 + report["avoided_usd"])


# --------------------------------------------------------------------------- #
# Settings and estimation
# --------------------------------------------------------------------------- #


def test_settings_load_from_the_openrouter_table(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "\n".join(
            [
                "[openrouter]",
                'base_url = "https://example.test/api/v1"',
                "context_cap = 4096",
                "prompt_cache = false",
                "max_spend_usd = 12.5",
                'provider_only = ["anthropic"]',
            ]
        ),
        encoding="utf-8",
    )
    settings = OpenRouterSettings.from_config_file(path)
    assert settings.base_url == "https://example.test/api/v1"
    assert settings.context_cap == 4096
    assert settings.prompt_cache is False
    assert settings.max_spend_usd == 12.5
    assert settings.provider_only == ("anthropic",)

    assert OpenRouterSettings.from_config_file(tmp_path / "missing.toml") == (
        OpenRouterSettings()
    )


def test_settings_digest_is_stable_and_sensitive() -> None:
    first = OpenRouterSettings(default_model="anthropic/claude-sonnet-4.6")
    second = OpenRouterSettings(default_model="anthropic/claude-sonnet-4.6")
    third = OpenRouterSettings(default_model="deepseek/deepseek-chat")
    assert first.digest == second.digest != third.digest


def test_project_config_digest_is_unchanged_by_the_openrouter_table() -> None:
    """The provider table must not invalidate recorded LM Studio campaigns."""

    from organon.config import load_config

    config = load_config()
    assert "openrouter" not in config.canonical_dict()


def test_campaign_cost_estimate_scales_by_measured_tokens_per_credit() -> None:
    """Credits bound *billed* tokens, which is not what a provider meters.

    The estimator used to assume the two were the same thing: one credit per
    thousand tokens, so 2,000 credits buys two million tokens.  v14 measured
    5,787 to 16,504 tokens per credit across three arms, because free round
    trips re-send the whole prefix and the credit meter never sees them, and
    the estimate came in 5.5x under the bill on the arm that talked most.
    """

    model = _client(FakeTransport()).model_info("anthropic/claude-sonnet-4.6")
    assert model is not None
    million = MEASURED_TOKENS_PER_CREDIT * 2_000 / 1_000_000
    uncached = estimate_campaign_cost_usd(model, credits=2_000)
    assert uncached == pytest.approx(0.75 * million * 3.0 + 0.25 * million * 15.0)
    cached = estimate_campaign_cost_usd(model, credits=2_000, cache_hit_rate=1.0)
    assert cached == pytest.approx(0.75 * million * 0.3 + 0.25 * million * 15.0)
    assert estimate_campaign_cost_usd(model, credits=0) == 0.0
    # The worst measured rate is the upper figure, and it is an estimate, not a
    # bound: --max-spend-usd is the only hard stop in the system.
    assert WORST_OBSERVED_TOKENS_PER_CREDIT > MEASURED_TOKENS_PER_CREDIT
    assert estimate_campaign_cost_usd(
        model, credits=2_000, tokens_per_credit=WORST_OBSERVED_TOKENS_PER_CREDIT
    ) > uncached


# --------------------------------------------------------------------------- #
# End-to-end: the adapter must drive the real campaign harness unchanged
# --------------------------------------------------------------------------- #


class CampaignTransport(FakeTransport):
    """Answers the campaign's chat turns with a scripted research program.

    Mirrors the scripted LM Studio campaign fixture, but at the HTTP layer, so
    the whole adapter — annotation, routing, usage parsing, metering — sits in
    the path the real harness drives.
    """

    def __init__(self) -> None:
        super().__init__()
        self.turns = 0

    @staticmethod
    def _tool_result(messages: list[Mapping[str, Any]], name: str) -> dict[str, Any]:
        for message in reversed(messages):
            if message.get("role") == "tool" and message.get("name") == name:
                payload = json.loads(message["content"])
                assert payload["ok"] is True, payload
                return payload
        raise AssertionError(f"missing successful {name} result")

    def _program(self, messages: list[Mapping[str, Any]]) -> list[tuple[str, dict]]:
        if self.turns == 1:
            return [
                (
                    "submit_predictor",
                    zero_dynamical_payload(),
                ),
                (
                    "build_instrument",
                    {
                        "center": 0.8,
                        "quality": 4.0,
                        "port": 0,
                        "gain": 1.0,
                    },
                ),
            ]
        if self.turns == 2:
            return [
                ("configure_experiment", {"duration": 0.08, "step": 0.01, "episode_seed": 7})
            ]
        if self.turns == 3:
            return [
                (
                    "attach_instrument",
                    {
                        "instrument_id": self._tool_result(messages, "build_instrument")[
                            "instrument_id"
                        ],
                        "experiment_id": self._tool_result(
                            messages, "configure_experiment"
                        )["experiment_id"],
                    },
                )
            ]
        return [
            (
                "run_experiment",
                {
                    "experiment_id": self._tool_result(messages, "configure_experiment")[
                        "experiment_id"
                    ]
                },
            )
        ]

    def __call__(self, method, url, payload, headers, timeout):  # type: ignore[override]
        if url.endswith("/models"):
            return super().__call__(method, url, payload, headers, timeout)
        self.calls.append({"method": method, "url": url, "payload": payload})
        self.turns += 1
        calls = [
            {
                "id": f"call-{self.turns}-{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for name, arguments in self._program(list(payload["messages"]))
        ]
        return HTTPResponse(
            200,
            {
                "id": f"gen-{self.turns}",
                "model": "anthropic/claude-sonnet-4.6",
                "provider": "Anthropic",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": calls,
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {"cached_tokens": 8},
                    "cost": 0.002,
                },
            },
            {},
        )


def test_openrouter_client_drives_a_real_campaign(tmp_path, monkeypatch) -> None:
    from decimal import Decimal as _Decimal

    from organon.campaign import run_model_campaign
    from organon.config import CampaignConfig, ModelConfig, OrganonConfig, PriceConfig

    config = OrganonConfig(
        prices=PriceConfig(
            token_per_1k=_Decimal("1"),
            experiment_run=_Decimal("20"),
            instrument_build=_Decimal("50"),
        ),
        model=ModelConfig(
            working_context_tokens=8_000, max_completion_tokens=16, temperature=0.0,
            compaction_max_tokens=32, compaction_reasoning_tokens=32
        ),
        campaign=CampaignConfig(
            initial_credits=_Decimal("70.020"),
            max_subagents=0,
            universe_seed=321,
            experiment_steps=8,
            checkpoint_fractions=(0.25, 0.75, 1.0),
            scheduled_wipe_fraction=0.75,
            max_turns=5,
        ),
    )
    transport = CampaignTransport()
    client = _client(transport, local_cache_dir=str(tmp_path / "cache"))
    # CampaignTransport always returns a ten-token synthetic prompt receipt.
    monkeypatch.setattr(client, "count_rendered_prompt", lambda payload: 10)

    result = run_model_campaign(
        tmp_path / "run",
        model="anthropic/claude-sonnet-4.6",
        campaign_id="openrouter-model",
        config=config,
        client=client,
        max_rounds=5,
        run_observability_attainment=False,
    )

    assert result.scorecard.status == "completed"
    assert result.ledger_verification.valid is True
    assert result.artifacts.scorecard.is_file()
    # Credits are metered from the returned usage counters exactly as with a
    # local model: four turns of 5 generated tokens at 1 credit per 1,000, plus the
    # instrument and experiment prices that exhaust the campaign budget.
    assert result.scorecard.credits["by_category"] == {
        "experiments": "20",
        "instruments": "50",
        "tokens": "0.020",
    }

    report = client.cost_report()
    assert report["upstream_requests"] >= 1
    assert report["cost_usd"] > 0
    # The campaign's context ceiling comes from the declared working context,
    # not from however much window each vendor happens to sell.
    assert client.context_length("anthropic/claude-sonnet-4.6") == 128_000
    # The immutable charter is a system prefix, so it carries a cache
    # breakpoint from turn one — with its text passed through unchanged.
    first_turn = transport.chat_calls[0]["payload"]
    roles = [message["role"] for message in first_turn["messages"]]
    assert roles == ["system", "system", "system", "user"]
    # The breakpoint lands at the end of the charter block, so the tool schemas
    # and all three charter layers are cached together from the first turn.
    assert _marked_indices(first_turn) == [2]
    assert "provider" in first_turn and first_turn["tools"]


def test_tool_schemas_count_toward_the_cacheable_prefix() -> None:
    """Tools precede the messages in the cached prefix and are highly stable.

    ORGANON's charter block alone is under Anthropic's 1,024-token minimum, so
    ignoring the ~1,900-token tool array would withhold the single most valuable
    breakpoint in the run.
    """

    transport = FakeTransport()
    client = _client(transport)
    short_charter = [
        {"role": "system", "content": "short charter"},
        {"role": "user", "content": "begin"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{index}",
                "description": "a priced laboratory tool. " * 30,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for index in range(17)
    ]
    client.chat(
        model="anthropic/claude-sonnet-4.6", messages=short_charter, tools=tools
    )
    assert _marked_indices(transport.chat_calls[0]["payload"]) == [0]

    # Without the tools the same prefix stays below the minimum.
    client.chat(model="anthropic/claude-sonnet-4.6", messages=short_charter)
    assert _marked_indices(transport.chat_calls[1]["payload"]) == []
