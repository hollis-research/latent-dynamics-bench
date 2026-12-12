"""Unit tests for zero-cost (:free) multi-provider routing, rate-limit headers, and adaptive pacing."""

from __future__ import annotations

import io
import json
import sqlite3
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from organon.labos import openrouter
from organon.labos.openrouter import (
    PRE_GENERATION_THROTTLE,
    HTTPResponse,
    OpenRouterClient,
    OpenRouterHTTPError,
    OpenRouterSettings,
    _retry_after_seconds,
)
from organon.labos.phase_spend import PhaseDispatchPaused, PhaseSpend, PhaseSpendError


FREE_MODEL = "meta/muse-ember-1.1:free"
FREE_BASE_MODEL = "meta/muse-ember-1.1"
PAID_MODEL = "google/gemini-4-neon"
USAGE_FREE = {
    "prompt_tokens": 18,
    "completion_tokens": 6,
    "total_tokens": 24,
    "cost": 0,
}


def _write_multi_free_policy(
    tmp_path: Path,
    *,
    route_entry: dict | None = None,
    endpoints: list[dict] | None = None,
    model: str = FREE_MODEL,
) -> Path:
    catalog_endpoints = endpoints or [
        {
            "tag": "google-vertex/global",
            "provider_name": "Google Vertex",
            "context_length": 32_768,
            "max_completion_tokens": 4_096,
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "tag": "meta",
            "provider_name": "Meta",
            "context_length": 32_768,
            "max_completion_tokens": 4_096,
            "pricing": {"prompt": "0", "completion": "0"},
        },
    ]
    catalog = {"data": {"id": model, "endpoints": catalog_endpoints}}
    (tmp_path / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    policy_path = tmp_path / "policy.json"
    entry = route_entry or {
        "allow_fallbacks": True,
        "provider_order": ["google-vertex/global", "meta"],
        "catalog": "catalog.json",
    }
    policy_path.write_text(
        json.dumps(
            {
                "ledger": "phase.sqlite3",
                "limit_usd": "1.00",
                "routes": {model: entry},
            }
        ),
        encoding="utf-8",
    )
    return policy_path


def _sse_event(**data) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\r\n\r\n"


def _sse_response(chunks: list[bytes], *, header: str | None = None) -> MagicMock:
    response = MagicMock()
    response.headers = {"content-type": "text/event-stream; charset=utf-8"}
    if header:
        response.headers["x-generation-id"] = header
    response.status = 200
    response.__enter__.return_value = response
    response.read1.side_effect = chunks
    return response


# --------------------------------------------------------------------------- #
# 1. Zero-cost multi-provider policy & provider switching on HTTP 429
# --------------------------------------------------------------------------- #


def test_zero_cost_multi_provider_policy_and_paid_pin_enforcement(tmp_path: Path) -> None:
    policy_path = _write_multi_free_policy(tmp_path)
    phase = PhaseSpend(str(policy_path))
    assert FREE_MODEL in phase.free_models
    assert FREE_MODEL in phase.allow_fallbacks_routes
    assert phase.allowed_providers[FREE_MODEL] == ("Google Vertex", "Meta")

    priced, amount = phase.price_request(
        {
            "model": FREE_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
            "provider": {"ignore": ["google-vertex/global"]},
        }
    )
    assert amount == 0
    assert priced["provider"]["allow_fallbacks"] is True
    assert priced["provider"]["order"] == ["google-vertex/global", "meta"]
    assert priced["provider"]["ignore"] == ["google-vertex/global"]
    assert priced["provider"]["max_price"] == {"prompt": 0.0, "completion": 0.0, "request": 0}

    # Wildcard pin="*" / provider="*" policy also allowed for zero-cost models.
    wildcard_dir = tmp_path / "wildcard"
    wildcard_dir.mkdir()
    wildcard_policy = _write_multi_free_policy(
        wildcard_dir,
        route_entry={"pin": "*", "catalog": "catalog.json"},
    )
    wildcard_phase = PhaseSpend(str(wildcard_policy))
    assert FREE_MODEL in wildcard_phase.free_models
    assert wildcard_phase.allowed_providers[FREE_MODEL] == ("*",)

    # Paid models MUST still reject allow_fallbacks=True and wildcard pins.
    paid_dir = tmp_path / "paid"
    paid_dir.mkdir()
    paid_endpoints = [
        {
            "tag": "google-ai-studio/flex",
            "provider_name": "Google AI Studio",
            "context_length": 16_000,
            "pricing": {"prompt": "0.000001", "completion": "0.000002", "internal_reasoning": "0.000002"},
        },
        {
            "tag": "google-vertex/global",
            "provider_name": "Google Vertex",
            "context_length": 16_000,
            "pricing": {"prompt": "0.000001", "completion": "0.000002", "internal_reasoning": "0.000002"},
        },
    ]
    bad_paid_policy = _write_multi_free_policy(
        paid_dir,
        model=PAID_MODEL,
        endpoints=paid_endpoints,
        route_entry={
            "allow_fallbacks": True,
            "provider_order": ["google-ai-studio/flex", "google-vertex/global"],
            "catalog": "catalog.json",
        },
    )
    with pytest.raises(PhaseSpendError, match="exact provider pin"):
        PhaseSpend(str(bad_paid_policy))

    strict_paid_policy = _write_multi_free_policy(
        paid_dir,
        model=PAID_MODEL,
        endpoints=paid_endpoints[:1],
        route_entry={"pin": "google-ai-studio/flex", "catalog": "catalog.json"},
    )
    with pytest.raises(PhaseSpendError, match="exact provider pin"):
        OpenRouterClient(
            api_key="fixture",
            settings=OpenRouterSettings(phase_spend_policy=str(strict_paid_policy)),
        )


def test_multi_provider_free_switches_provider_on_429_and_accepts_stripped_free_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = _write_multi_free_policy(tmp_path)
    sleeps: list[float] = []
    sent_payloads: list[dict] = []

    err_429 = urllib.error.HTTPError(
        "http://offline",
        429,
        "rate limit",
        {"Retry-After": "45"},
        io.BytesIO(
            json.dumps(
                {
                    "error": {
                        "code": 429,
                        "message": "Upstream throttled",
                        "metadata": {"provider_name": "Google Vertex"},
                    }
                }
            ).encode("utf-8")
        ),
    )
    ok_stream = _sse_response(
        [
            _sse_event(id="gen-meta-1", model=FREE_BASE_MODEL, provider="Meta", choices=[]),
            _sse_event(
                choices=[{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
            ),
            _sse_event(choices=[], usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}),
            b"data: [DONE]\n\n",
        ]
    )

    opener = MagicMock()
    outcomes = [err_429, ok_stream]

    def fake_open(req, timeout=None):
        sent_payloads.append(json.loads(req.data))
        item = outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    opener.open.side_effect = fake_open
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)

    client = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            phase_spend_policy=str(policy_path),
            stream_liveness_seconds=5.0,
            stream_rate_limit_retries=20,
            retries=0,
        ),
        sleep=sleeps.append,
    )
    client._models = ()

    result = client.chat(
        model=FREE_MODEL,
        max_tokens=64,
        messages=[{"role": "user", "content": "hello"}],
    )
    assert result.content == "ok"
    assert result.provider == "Meta"
    assert len(sent_payloads) == 2

    # First attempt used initial order without ignore.
    assert sent_payloads[0]["provider"]["order"] == ["google-vertex/global", "meta"]
    assert "ignore" not in sent_payloads[0]["provider"]
    assert sent_payloads[0]["provider"]["allow_fallbacks"] is True

    # Second attempt immediately switched to 'meta' and ignored 'google-vertex/global'.
    assert sent_payloads[1]["provider"]["order"] == ["meta", "google-vertex/global"]
    assert sent_payloads[1]["provider"]["ignore"] == ["google-vertex/global"]
    assert sent_payloads[1]["provider"]["allow_fallbacks"] is True

    # Immediate switch used short 1.5s delay (instead of 45s) and did NOT pause shared ledger.
    assert sleeps == [1.5]
    assert client.phase_spend.admission_delay(FREE_MODEL) == 0.0


def test_exhausting_all_providers_falls_back_to_backoff_and_pause_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = _write_multi_free_policy(tmp_path)
    sleeps: list[float] = []
    sent_payloads: list[dict] = []
    clock = [1000.0]
    monkeypatch.setattr("organon.labos.phase_spend.time", lambda: clock[0])

    def _make_429(provider_name: str, retry_after: str) -> urllib.error.HTTPError:
        return urllib.error.HTTPError(
            "http://offline",
            429,
            "rate limit",
            {"Retry-After": retry_after},
            io.BytesIO(
                json.dumps(
                    {"error": {"code": 429, "metadata": {"provider_name": provider_name}}}
                ).encode("utf-8")
            ),
        )

    ok_stream = _sse_response(
        [
            _sse_event(id="gen-ok", model=FREE_MODEL, provider="Google Vertex", choices=[]),
            _sse_event(choices=[{"index": 0, "delta": {"content": "recovered"}, "finish_reason": "stop"}]),
            _sse_event(choices=[], usage=USAGE_FREE),
            b"data: [DONE]\n\n",
        ]
    )
    outcomes = [_make_429("Google Vertex", "10"), _make_429("Meta", "12"), ok_stream]
    opener = MagicMock()

    def fake_open(req, timeout=None):
        sent_payloads.append(json.loads(req.data))
        item = outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    opener.open.side_effect = fake_open
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    client = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            phase_spend_policy=str(policy_path),
            stream_liveness_seconds=5.0,
            stream_rate_limit_retries=20,
            retries=0,
        ),
        sleep=fake_sleep,
    )
    client._models = ()

    result = client.chat(
        model=FREE_MODEL,
        max_tokens=64,
        messages=[{"role": "user", "content": "hello"}],
    )
    assert result.content == "recovered"
    assert len(sent_payloads) == 3
    # 1st switch: 1.5s; 2nd (both cooled down -> no alternative): 12.0s via pause_dispatch.
    assert sleeps == [1.5, 12.0]
    # On 3rd attempt (all cooled), ignore must NOT block all providers.
    assert "ignore" not in sent_payloads[2]["provider"]


# --------------------------------------------------------------------------- #
# 2. Retry-After, X-RateLimit-Reset (epoch ms), and JSON metadata parsing
# --------------------------------------------------------------------------- #


def test_retry_after_and_x_ratelimit_reset_headers_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openrouter.time, "time", lambda: 1_765_240_000.0)

    # Top-level X-RateLimit-Reset in epoch milliseconds (> 1e11).
    assert _retry_after_seconds({"X-RateLimit-Reset": "1765240014500"}) == pytest.approx(14.5)
    # Epoch seconds also supported.
    assert _retry_after_seconds({"x-ratelimit-reset": "1765240010"}) == pytest.approx(10.0)
    # Clamped to [0.5, 180.0].
    assert _retry_after_seconds({"x-ratelimit-reset": "1765240000100"}) == 0.5
    assert _retry_after_seconds({"x-ratelimit-reset": "1765249999000"}) == 180.0
    assert _retry_after_seconds({"retry-after": "0.1"}) == 0.5
    assert _retry_after_seconds({"retry-after": "9999"}) == 180.0

    # Fallback to error.metadata.headers when top-level headers omit retry info.
    body_reset = {
        "error": {
            "code": 429,
            "metadata": {"headers": {"X-RateLimit-Reset": "1765240022000"}},
        }
    }
    assert _retry_after_seconds({}, body_reset) == pytest.approx(22.0)

    body_retry = json.dumps(
        {"error": {"code": 429, "metadata": {"headers": {"Retry-After": "19"}}}}
    )
    assert _retry_after_seconds({}, body_retry) == pytest.approx(19.0)


# --------------------------------------------------------------------------- #
# 3. Adaptive pacing slowdown & decay + on_rate_limit_wait heartbeats
# --------------------------------------------------------------------------- #


def test_adaptive_pacing_ramps_on_429_paces_subsequent_calls_and_decays_on_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = _write_multi_free_policy(
        tmp_path,
        endpoints=[
            {
                "tag": "meta",
                "provider_name": "Meta",
                "context_length": 32_768,
                "pricing": {"prompt": "0", "completion": "0"},
            }
        ],
        route_entry={"pin": "meta", "catalog": "catalog.json"},
    )
    now = [500.0]
    clock = [1000.0]
    monkeypatch.setattr(openrouter.time, "monotonic", lambda: now[0])
    monkeypatch.setattr("organon.labos.phase_spend.time", lambda: clock[0])
    sleeps: list[float] = []
    heartbeats: list[tuple[float, int, str]] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds
        clock[0] += seconds

    def _err_429() -> urllib.error.HTTPError:
        return urllib.error.HTTPError(
            "http://offline",
            429,
            "rate limit",
            {"Retry-After": "1"},
            io.BytesIO(b'{"error":{"code":429}}'),
        )

    def _ok_stream(content: str) -> MagicMock:
        return _sse_response(
            [
                _sse_event(id=f"gen-{content}", model=FREE_MODEL, provider="Meta", choices=[]),
                _sse_event(choices=[{"index": 0, "delta": {"content": content}, "finish_reason": "stop"}]),
                _sse_event(choices=[], usage=USAGE_FREE),
                b"data: [DONE]\n\n",
            ]
        )

    outcomes = [_err_429(), _err_429(), _ok_stream("turn1"), _ok_stream("turn2")]
    opener = MagicMock()
    opener.open.side_effect = outcomes
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)

    client = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=("meta",),
            phase_spend_policy=str(policy_path),
            stream_liveness_seconds=5.0,
            stream_rate_limit_retries=20,
            backoff_seconds=1.0,
            retries=0,
        ),
        sleep=fake_sleep,
        on_rate_limit_wait=lambda s, r, msg: heartbeats.append((s, r, msg)),
    )
    client._models = ()

    res1 = client.chat(model=FREE_MODEL, max_tokens=64, messages=[{"role": "user", "content": "t1"}])
    assert res1.content == "turn1"
    # Two 429s: 4.0 -> 7.0, then clean 200 decays 7.0 * 0.80 = 5.6.
    assert client._consecutive_rate_limits == 0
    assert client._adaptive_pace_seconds == pytest.approx(5.6)

    # Immediate next turn must sleep adaptive pace ~5.6s before dispatching, with heartbeat!
    sleeps.clear()
    heartbeats.clear()
    now[0] += 0.6  # 0.6s elapsed since last request -> 5.0s remaining pace
    res2 = client.chat(model=FREE_MODEL, max_tokens=64, messages=[{"role": "user", "content": "t2"}])
    assert res2.content == "turn2"
    assert sleeps == [pytest.approx(5.0)]
    assert any("adaptive_pace" in msg for _, _, msg in heartbeats)
    # Second clean 200 decays 5.6 * 0.80 = 4.48.
    assert client._adaptive_pace_seconds == pytest.approx(4.48)

    # Decaying below 1.5 resets adaptive pace to 0.0.
    client._adaptive_pace_seconds = 1.4
    client._record_rate_limit_success()
    assert client._adaptive_pace_seconds == 0.0


# --------------------------------------------------------------------------- #
# 4. Retry budget up to 24, zero-cost 429 handling, and admission deadline
# --------------------------------------------------------------------------- #


def test_stream_rate_limit_retries_20_and_zero_cost_429_with_gen_id_and_long_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = _write_multi_free_policy(
        tmp_path,
        endpoints=[
            {
                "tag": "meta",
                "provider_name": "Meta",
                "context_length": 32_768,
                "pricing": {"prompt": "0", "completion": "0"},
            }
        ],
        route_entry={"pin": "meta", "catalog": "catalog.json"},
    )

    with pytest.raises(ValueError, match="0..24"):
        OpenRouterClient(
            api_key="fixture",
            settings=OpenRouterSettings(
                provider_only=("meta",),
                phase_spend_policy=str(policy_path),
                stream_liveness_seconds=5.0,
                stream_rate_limit_retries=25,
            ),
        )

    heartbeats: list[tuple[float, int, str]] = []
    sleeps: list[float] = []
    clock = [100.0]
    monkeypatch.setattr("organon.labos.phase_spend.time", lambda: clock[0])

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    # Zero-cost 429 WITH x-generation-id and wrapped non-choices body must still retry cleanly!
    err_429_with_gen = urllib.error.HTTPError(
        "http://offline",
        429,
        "rate limit",
        {"x-generation-id": "gen-free-429", "Retry-After": "120"},
        io.BytesIO(b'{"error":{"code":429,"message":"Provider overloaded"}}'),
    )
    ok_stream = _sse_response(
        [
            _sse_event(id="gen-free-ok", model=FREE_MODEL, provider="Meta", choices=[]),
            _sse_event(choices=[{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]),
            _sse_event(choices=[], usage=USAGE_FREE),
            b"data: [DONE]\n\n",
        ]
    )
    opener = MagicMock()
    opener.open.side_effect = [err_429_with_gen, ok_stream]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)

    # Notice timeout=10.0 < 120s Retry-After: extended admission_deadline (900s) prevents false abort!
    client = OpenRouterClient(
        api_key="fixture",
        timeout=10.0,
        settings=OpenRouterSettings(
            provider_only=("meta",),
            phase_spend_policy=str(policy_path),
            stream_liveness_seconds=5.0,
            stream_rate_limit_retries=20,
            retries=0,
        ),
        sleep=fake_sleep,
        on_rate_limit_wait=lambda s, r, msg: heartbeats.append((s, r, msg)),
    )
    client._models = ()

    res = client.chat(model=FREE_MODEL, max_tokens=64, messages=[{"role": "user", "content": "hi"}])
    assert res.content == "ok"
    assert sum(sleeps) == pytest.approx(120.0)
    assert len(heartbeats) == 12  # 120s chunked into 10s heartbeats
    assert all(msg.startswith("dispatch_paused:") for _, _, msg in heartbeats)

    with sqlite3.connect(client.phase_spend.path) as db:
        rows = db.execute(
            "SELECT attempts.status, receipt_usd, interruption "
            "FROM attempts JOIN stream_attempts ON attempts.id=stream_attempts.attempt "
            "ORDER BY attempts.id"
        ).fetchall()
    assert rows[0] == ("settled", "0", PRE_GENERATION_THROTTLE)
    assert rows[1] == ("settled", "0", None)
