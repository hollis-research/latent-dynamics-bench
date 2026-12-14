import hashlib
import io
import json
import sqlite3
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from unittest.mock import MagicMock

import pytest

from organon.labos.openrouter import (
    OpenRouterClient,
    OpenRouterSettings,
    OpenRouterStreamInterrupted,
)

MODEL = "google/gemini-4-neon"
PIN = "google-ai-studio/flex"
PROVIDER = "Google AI Studio"
USAGE = {
    "prompt_tokens": 23,
    "completion_tokens": 8,
    "total_tokens": 31,
    "completion_tokens_details": {"reasoning_tokens": 4},
    "cost": 0.0001,
}
GENERATION = "gen-fixture"


@pytest.fixture
def phase_policy(tmp_path):
    catalog = {
        "data": {
            "id": MODEL,
            "endpoints": [{
                "tag": PIN,
                "provider_name": PROVIDER,
                "service_tier": "flex",
                "context_length": 1000,
                "pricing": {"prompt": "0.000001", "completion": "0.000002", "internal_reasoning": "0.000002"},
            }],
        }
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({
        "ledger": "phase.sqlite3",
        "limit_usd": "0.010",
        "routes": {MODEL: {"pin": PIN, "catalog": "catalog.json", "service_tier": "flex"}},
    }))
    return path


def _client(policy, **settings):
    settings.setdefault("stream_liveness_seconds", 5)
    client = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(PIN,),
            phase_spend_policy=str(policy),
            **settings,
        ),
        sleep=lambda _: None,
    )
    client._models = ()  # Cost reporting may consult the catalogue.
    return client


def _rows(client):
    with sqlite3.connect(client.phase_spend.path) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("""
            SELECT attempts.id, generation, attempts.status AS billing_status,
                stream_attempts.status AS stream_status, receipt_usd, usage_json,
                response_json, request_sha256, interruption
            FROM attempts JOIN stream_attempts ON attempts.id=stream_attempts.attempt
            ORDER BY attempts.id
        """)]


def _post(client, messages=None):
    return client.chat(
        model=MODEL, max_tokens=128,
        messages=messages or [{"role": "user", "content": "Fixture prompt"}],
    )


def _event(**data):
    return b"data: " + json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\r\n\r\n"


def _choice(delta=None, finish=None, **fields):
    return _event(choices=[{
        "index": 0, "delta": delta or {}, "finish_reason": finish, **fields,
    }])


def _start(*, generation=GENERATION, provider=PROVIDER):
    return _event(id=generation, model=MODEL, provider=provider, service_tier="flex", choices=[])


def _response(chunks, *, header=None):
    response = MagicMock()
    response.headers = {"content-type": "text/event-stream; charset=utf-8"}
    if header:
        response.headers["x-generation-id"] = header
    response.status = 200
    response.__enter__.return_value = response
    response.read1.side_effect = chunks
    return response


def _opener(monkeypatch, responses):
    opener = MagicMock()
    opener.open.side_effect = responses
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)
    return opener


def test_stream_journals_generation_usage_and_replays_signed_parallel_calls(phase_policy, monkeypatch):
    client = _client(phase_policy)
    first_call = {"id": "call-a", "type": "function", "function": {"name": "read_label"}}
    second_call = {"id": "call-b", "type": "function", "function": {
        "name": "read_label", "arguments": '{"label":"fir"}',
    }}
    detail = {"id": "call-a", "type": "reasoning.encrypted", "format": "google-gemini-v1", "index": 0}
    signature = {"google": {"thought_signature": "Sig1==.Opaque/2+"}}
    first_args = {"index": 0, "function": {"arguments": '"cèdre"}'}, "extra_content": signature}

    def work_chunks():
        yield b": OPENROUTER PROCESSING\r\n\r\n"
        yield _start()
        pending = _rows(client)[0]
        assert (pending["generation"], pending["billing_status"], pending["stream_status"]) == (
            GENERATION, "pending", "pending",
        )
        yield _choice({"reasoning_details": [{**detail, "data": "Opaque."}]})
        yield _choice({"tool_calls": [{"index": 1, **second_call}, {
            "index": 0, **first_call, "function": {"name": "read_label", "arguments": '{"label":'},
        }]})
        chunk = _choice({"tool_calls": [first_args], "reasoning_details": [
            {"index": 0, "data": "Fragment=="},
        ]})
        split = chunk.index("è".encode()) + 1
        yield chunk[:split]
        yield chunk[split:]
        yield _choice(finish="tool_calls", native_finish_reason="STOP")
        yield _event(choices=[], usage=USAGE)
        before_done = _rows(client)[0]
        assert json.loads(before_done["usage_json"]) == USAGE
        assert before_done["response_json"] is None
        yield b"data: [DONE]\n\n"
        pytest.fail("a closed stream should return without waiting for EOF")

    work = _response(work_chunks())
    replay = _response(iter([
        _start(generation="gen-replay"),
        _choice({"role": "assistant", "content": "Received."}, finish="stop"),
        _event(usage=USAGE, choices=[]),
        b"data: [DONE]\n\n",
    ]))
    opener = _opener(monkeypatch, [work, replay])
    result = _post(client)
    assert result.message == {
        "role": "assistant",
        "content": None,
        "reasoning_details": [{**detail, "data": "Opaque.Fragment=="}],
        "tool_calls": [
            {**first_call, "function": {"name": "read_label", "arguments": '{"label":"cèdre"}'},
             "extra_content": signature},
            second_call,
        ],
    }
    assert [call.arguments for call in result.tool_calls] == [{"label": "cèdre"}, {"label": "fir"}]
    assert result.usage.reasoning_tokens == 4
    assert result.native_finish_reason == "STOP"
    first = _rows(client)[0]
    assert first["stream_status"] == "completed"
    assert first["billing_status"] == "settled"
    assert json.loads(first["response_json"]) == result.raw
    request = opener.open.call_args.args[0]
    assert first["request_sha256"] == hashlib.sha256(request.data).hexdigest()
    wire = json.loads(request.data)
    assert wire["provider"]["only"] == [PIN]
    assert wire["provider"]["allow_fallbacks"] is False
    assert wire["service_tier"] == "flex"
    assert wire["stream"] is True
    assert wire["stream_options"] == {"include_usage": True}
    assert request.get_header("Accept") == "text/event-stream"
    assert request.get_header("X-openrouter-cache") == "false"
    assert opener.open.call_args.kwargs["timeout"] == 5

    history = [{"role": "user", "content": "Fixture prompt"}, result.message]
    history += [{"role": "tool", "tool_call_id": call.id, "content": "{}"} for call in result.tool_calls]
    assert _post(client, history).content == "Received."
    replay_wire = json.loads(opener.open.call_args.args[0].data)
    assert replay_wire["messages"] == history


def test_stream_keeps_text_and_signed_reasoning_records_at_same_index(phase_policy, monkeypatch):
    client = _client(phase_policy)
    text = {"index": 0, "type": "reasoning.text", "text": "Visible "}
    signed = {"index": 0, "type": "reasoning.encrypted", "data": "Opaque", "id": "signature"}
    response = _response(iter([
        _start(),
        _choice({"reasoning_details": [text], "reasoning": "Visible "}),
        _choice({"reasoning_details": [signed]}),
        _choice({"reasoning_details": [{"index": 0, "text": "reasoning"}, {"index": 0, "data": "=="}],
                 "reasoning": "reasoning", "content": "Answer"}, finish="stop"),
        _event(choices=[], usage=USAGE),
        b"data: [DONE]\n\n",
    ]))
    replay = _response(iter([
        _start(generation="gen-replay"), _choice({"content": "OK"}, finish="stop"),
        _event(choices=[], usage=USAGE), b"data: [DONE]\n\n",
    ]))
    opener = _opener(monkeypatch, [response, replay])
    result = _post(client)
    assert result.content == "Answer"
    assert result.message["reasoning"] == "Visible reasoning"
    assert result.message["reasoning_details"] == [{**text, "text": "Visible reasoning"}, {**signed, "data": "Opaque=="}]
    assert result.usage.reasoning_tokens == 4
    assert _rows(client)[0]["billing_status"] == "settled"
    history = [{"role": "user", "content": "Fixture prompt"}, result.message]
    _post(client, history)
    assert json.loads(opener.open.call_args.args[0].data)["messages"] == history


@pytest.mark.parametrize(
    ("terminal_event", "expect_billing", "error"),
    [
        (b"", "settled", "without \\[DONE\\]"),
        (TimeoutError(), "settled", "liveness timeout"),
        (b"data: [DONE]\n\n", "unknown", "omitted terminal usage"),
    ],
)
def test_unusable_stream_has_no_scientific_response(phase_policy, monkeypatch, terminal_event, expect_billing, error):
    client = _client(phase_policy)
    events = [
        _start(), _event(choices=[], usage={"prompt_tokens": 0, "completion_tokens": 0}),
        _choice({"content": "unusable"}, finish="stop"),
    ]
    if expect_billing == "settled":
        events.append(_event(usage=USAGE, choices=[]))
    opener = _opener(monkeypatch, [_response([*events, terminal_event])])

    with pytest.raises(OpenRouterStreamInterrupted, match=error) as interrupted:
        _post(client)

    assert opener.open.call_count == 1
    [row] = _rows(client)
    assert row["generation"] == GENERATION
    assert row["billing_status"] == expect_billing
    assert row["stream_status"] == "interrupted"
    assert row["response_json"] is None
    if expect_billing == "settled":
        assert json.loads(row["usage_json"]) == USAGE
        assert row["receipt_usd"] == "0.0001"
        assert interrupted.value.verified_usage.completion_tokens == 8
        assert interrupted.value.verified_usage.reasoning_tokens == 4
    else:
        assert row["usage_json"] is None
        assert interrupted.value.verified_usage is None


def test_header_generation_is_durable_before_first_read(phase_policy, monkeypatch):
    client = _client(phase_policy)
    response = _response([], header=GENERATION)

    def timed_out_before_first_event(_):
        [pending] = _rows(client)
        assert pending["generation"] == GENERATION
        assert pending["stream_status"] == "pending"
        raise TimeoutError

    response.read1.side_effect = timed_out_before_first_event
    opener = _opener(monkeypatch, [response])
    with pytest.raises(OpenRouterStreamInterrupted, match="liveness"):
        _post(client)
    [row] = _rows(client)
    assert row["generation"] == GENERATION
    assert row["stream_status"] == "interrupted"
    assert row["billing_status"] == "unknown"
    assert opener.open.call_count == 1



def test_liveness_expires_a_silent_open_socket(phase_policy, monkeypatch):
    monkeypatch.setenv("no_proxy", "*")
    release = Event()
    entered = Event()

    class SilentStream(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Generation-ID", GENERATION)
            self.end_headers()
            self.wfile.write(_start())
            self.wfile.flush()
            entered.set()
            release.wait(5)

    with ThreadingHTTPServer(("127.0.0.1", 0), SilentStream) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = _client(
                phase_policy, base_url=f"http://127.0.0.1:{server.server_port}",
                timeout_seconds=4, stream_liveness_seconds=0.3,
            )
            with pytest.raises(OpenRouterStreamInterrupted, match="liveness timeout"):
                _post(client)
            assert entered.is_set()
        finally:
            release.set()
            server.shutdown()
            thread.join()
    [row] = _rows(client)
    assert (row["generation"], row["stream_status"], row["billing_status"]) == (
        GENERATION, "interrupted", "unknown",
    )



def test_keepalives_do_not_extend_the_request_deadline(phase_policy, monkeypatch):
    client = _client(phase_policy, timeout_seconds=7, stream_liveness_seconds=2)
    timestamp = 0.0

    def next_chunk(_):
        nonlocal timestamp
        timestamp += 1.5
        return b": OPENROUTER PROCESSING\n\n"

    response = _response([], header=GENERATION)
    response.read1.side_effect = next_chunk
    opener = _opener(monkeypatch, [response])
    monkeypatch.setattr("organon.labos.openrouter.time.monotonic", lambda: timestamp)

    with pytest.raises(OpenRouterStreamInterrupted, match="request deadline"):
        _post(client)

    assert opener.open.call_count == 1
    assert response.read1.call_count == 5
    [row] = _rows(client)
    assert row["generation"] == GENERATION
    assert row["stream_status"] == "interrupted"


def test_conflicting_generation_cannot_settle_an_observed_receipt(phase_policy, monkeypatch):
    client = _client(phase_policy)
    events = [_start(), _choice(finish="stop"), _event(usage=USAGE), _start(generation="gen-other")]
    opener = _opener(monkeypatch, [_response(events, header=GENERATION)])
    with pytest.raises(OpenRouterStreamInterrupted, match="generation IDs disagree") as interrupted:
        _post(client)
    [row] = _rows(client)
    assert row["generation"] == GENERATION
    assert row["billing_status"] == "unknown"
    assert json.loads(row["usage_json"]) == USAGE
    assert row["response_json"] is None
    assert interrupted.value.verified_usage is None
    assert opener.open.call_count == 1


def test_pinned_provider_and_stream_error_checks(phase_policy, monkeypatch):
    client = _client(phase_policy)
    opener = _opener(monkeypatch, [
        _response([_start(provider="Other"), _choice(finish="stop"), _event(usage=USAGE), b"data: [DONE]\n\n"]),
        _response([_start(), _choice({"content": "partial"}), _event(
            error={"code": 502}, choices=[{"index": 0, "delta": {}, "finish_reason": "error"}], usage=USAGE,
        ), b"data: [DONE]\n\n"]),
    ])
    with pytest.raises(OpenRouterStreamInterrupted, match="requested model and provider") as unpinned:
        _post(client)
    assert unpinned.value.verified_usage is None
    with pytest.raises(OpenRouterStreamInterrupted, match="error after starting") as matched:
        _post(client)
    assert matched.value.verified_usage.completion_tokens == 8
    assert opener.open.call_count == 2
    assert [row["stream_status"] for row in _rows(client)] == ["interrupted", "interrupted"]
    assert [row["billing_status"] for row in _rows(client)] == ["settled", "settled"]


def test_explicit_pre_generation_rate_limit_can_retry(phase_policy, monkeypatch):
    client = _client(phase_policy)
    error = urllib.error.HTTPError(
        "http://offline", 429, "rate limit", {},
        io.BytesIO(b'{"error":{"code":429,"message":"Rate limit"}}'),
    )
    response = _response([
        _start(), _choice({"content": "done"}, finish="stop"),
        _event(usage=USAGE), b"data: [DONE]\n\n",
    ])
    opener = _opener(monkeypatch, [error, response])
    assert _post(client).content == "done"
    first, second = _rows(client)
    assert (first["stream_status"], first["receipt_usd"]) == ("interrupted", "0")
    assert second["stream_status"] == "completed"
    assert opener.open.call_count == 2


def test_streaming_setting_is_opt_in_and_requires_durable_phase_policy():
    original = OpenRouterSettings()
    assert "stream_liveness_seconds" not in original.canonical_dict()
    settings = OpenRouterSettings.from_mapping({"stream_liveness_seconds": 12})
    assert settings.canonical_dict()["stream_liveness_seconds"] == 12
    assert settings.digest != original.digest
    with pytest.raises(ValueError, match="phase spend policy"):
        OpenRouterClient(api_key="fixture", settings=settings)


def test_research_admission_preserves_both_terminal_reservations(phase_policy):
    from organon.labos.phase_spend import PhaseDrawSpendLimit

    spend = _client(phase_policy).phase_spend
    spend.draw_limit = (0, 300)
    spend.terminal_reserve_nanos = 200
    spend.reserve(MODEL, 100)
    with pytest.raises(PhaseDrawSpendLimit):
        spend.reserve(MODEL, 1)
    spend.terminal_stage = True
    spend.reserve(MODEL, 100)
    spend.reserve(MODEL, 100)
    with pytest.raises(PhaseDrawSpendLimit):
        spend.reserve(MODEL, 1)


@pytest.mark.parametrize("generation", [None, "gen-ambiguous"])
def test_stream_throttle_shares_pause_and_only_retries_a_certain_rejection(phase_policy, monkeypatch, generation):
    from organon.labos.phase_spend import PhaseSpend
    from organon.labos.openrouter import PRE_GENERATION_THROTTLE

    client = _client(phase_policy, retries=0, stream_rate_limit_retries=2)
    peer = PhaseSpend(str(phase_policy))
    clock = [100.0]
    monkeypatch.setattr("organon.labos.phase_spend.time", lambda: clock[0])
    headers = {"Retry-After": "7"}
    if generation:
        headers["x-generation-id"] = generation
    error = urllib.error.HTTPError("http://offline", 429, "rate limit", headers,
                                  io.BytesIO(b'{"error":{"code":429,"message":"Rate limit"}}'))
    response = _response([_start(), _choice({"content": "done"}, finish="stop"),
                          _event(usage=USAGE), b"data: [DONE]\n\n"])
    opener = _opener(monkeypatch, [error, response])

    def wait(seconds):
        from organon.labos.phase_spend import PhaseDispatchPaused

        assert seconds == 7
        with pytest.raises(PhaseDispatchPaused):
            peer.reserve(MODEL, 1)
        clock[0] += seconds

    client._sleep = wait
    if generation:
        with pytest.raises(OpenRouterStreamInterrupted, match="billing review"):
            _post(client)
        row, = _rows(client)
        assert row["billing_status"] == "unknown" and row["generation"] == generation
        assert opener.open.call_count == 1
    else:
        assert _post(client).content == "done"
        rejected, recovered = _rows(client)
        assert rejected["interruption"] == PRE_GENERATION_THROTTLE and rejected["receipt_usd"] == "0"
        assert rejected["request_sha256"] == recovered["request_sha256"]
        assert recovered["stream_status"] == "completed" and opener.open.call_count == 2


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (500, b'{"error":{"code":500,"message":"Internal Server Error"}}'),
        (502, b"Bad Gateway"),
        (503, b""),
        (504, b'{"error":{"code":504,"message":"Gateway Timeout"}}'),
    ],
)
def test_pre_generation_transient_5xx_retries_and_recovers(
    phase_policy, monkeypatch, status: int, body: bytes
):
    from organon.labos.openrouter import PRE_GENERATION_TRANSIENT_5XX

    sleeps: list[float] = []
    client = _client(phase_policy, retries=0, stream_rate_limit_retries=0)
    client._sleep = sleeps.append
    error = urllib.error.HTTPError("http://offline", status, "upstream error", {}, io.BytesIO(body))
    response = _response([
        _start(),
        _choice({"content": "done"}, finish="stop"),
        _event(usage=USAGE),
        b"data: [DONE]\n\n",
    ])
    opener = _opener(monkeypatch, [error, response])

    assert _post(client).content == "done"
    assert sleeps == [5.0]
    assert client.cost.retries == 1
    assert opener.open.call_count == 2
    first, second = _rows(client)
    assert first["stream_status"] == "interrupted"
    assert first["billing_status"] == "settled"
    assert first["receipt_usd"] == "0"
    assert first["interruption"] == PRE_GENERATION_TRANSIENT_5XX
    assert second["stream_status"] == "completed"


def test_pre_generation_transient_5xx_exhausts_bounded_backoff(phase_policy, monkeypatch):
    from organon.labos.openrouter import PRE_GENERATION_TRANSIENT_5XX, TRANSIENT_5XX_BACKOFF_SECONDS

    sleeps: list[float] = []
    client = _client(phase_policy, retries=0, stream_rate_limit_retries=0)
    client._sleep = sleeps.append
    errors = [
        urllib.error.HTTPError("http://offline", 503, "unavailable", {}, io.BytesIO(b"Service Unavailable"))
        for _ in range(len(TRANSIENT_5XX_BACKOFF_SECONDS) + 1)
    ]
    opener = _opener(monkeypatch, errors)

    with pytest.raises(OpenRouterStreamInterrupted, match="persisted after 4 attempts"):
        _post(client)

    assert sleeps == list(TRANSIENT_5XX_BACKOFF_SECONDS)
    assert client.cost.retries == len(TRANSIENT_5XX_BACKOFF_SECONDS)
    assert opener.open.call_count == len(TRANSIENT_5XX_BACKOFF_SECONDS) + 1
    rows = _rows(client)
    assert len(rows) == len(TRANSIENT_5XX_BACKOFF_SECONDS) + 1
    assert all(r["stream_status"] == "interrupted" and r["receipt_usd"] == "0" for r in rows)
    assert all(r["interruption"] == PRE_GENERATION_TRANSIENT_5XX for r in rows)


@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ({"x-generation-id": "gen-5xx-started"}, b'{"error":{"code":502}}'),
        ({}, b'{"id":"gen-body-id","error":{"code":503}}'),
        ({}, b'{"choices":[{"delta":{"content":"hi"}}],"error":{"code":500}}'),
        ({}, b'{"usage":{"prompt_tokens":1,"completion_tokens":1},"error":{"code":504}}'),
    ],
)
def test_5xx_after_generation_is_not_retried(phase_policy, monkeypatch, headers: dict[str, str], body: bytes):
    sleeps: list[float] = []
    client = _client(phase_policy, retries=0, stream_rate_limit_retries=2)
    client._sleep = sleeps.append
    error = urllib.error.HTTPError("http://offline", 502, "bad gateway", headers, io.BytesIO(body))
    opener = _opener(monkeypatch, [error])

    with pytest.raises(OpenRouterStreamInterrupted, match="billing review"):
        _post(client)

    assert sleeps == []
    assert client.cost.retries == 0
    assert opener.open.call_count == 1
    (row,) = _rows(client)
    assert row["billing_status"] == "unknown"
