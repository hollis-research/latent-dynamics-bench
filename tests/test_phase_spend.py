import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from threading import Event

import pytest

from organon.labos.openrouter import (
    HTTPResponse,
    OpenRouterClient,
    OpenRouterConnectTimeout,
    OpenRouterHTTPError,
    OpenRouterSettings,
)
from organon.labos.phase_spend import PhaseAdmissionExpired, PhaseDrawSpendLimit, PhaseSpend, PhaseSpendError

MODEL = "lab/model"
PIN = "host/fp8"


@pytest.fixture
def policy(tmp_path):
    catalog = {
        "data": {
            "id": MODEL,
            "endpoints": [
                {
                    "tag": PIN,
                    "provider_name": "Host",
                    "context_length": 1000,
                    "pricing": {
                        "prompt": "0.000001",
                        "completion": "0.000002",
                        "input_cache_read": "0.0000002",
                    },
                }
            ],
        }
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps(
            {
                "ledger": "phase.sqlite3",
                "limit_usd": "0.0015",
                "routes": {MODEL: {"pin": PIN, "catalog": "catalog.json"}},
            }
        )
    )
    return path


def client(policy, transport):
    return OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(PIN,),
            phase_spend_policy=str(policy),
            local_cache_dir=str(policy.parent / "unused-response-cache"),
        ),
        transport=transport,
        sleep=lambda _: None,
    )


def test_draw_guard_counts_pending_requests_and_resets_at_new_draw(policy):
    first = PhaseSpend(str(policy))
    first.draw_limit = (0, 120_000)
    historical = first.reserve(MODEL, 80_000)
    with pytest.raises(PhaseDrawSpendLimit):
        first.reserve(MODEL, 50_000)
    first.settle(historical, "0.00004", "gen-first")
    pending = first.reserve(MODEL, 70_000)
    with pytest.raises(PhaseDrawSpendLimit):
        first.reserve(MODEL, 11_000)
    first.settle(pending, "0.00007", "gen-second")
    second = PhaseSpend(str(policy))
    second.draw_limit = (pending, 120_000)
    assert second.reserve(MODEL, 120_000) > pending


def test_operator_deadline_keeps_inflight_settlement_and_refuses_next_reservation(policy, monkeypatch):
    from organon.labos import phase_spend

    tick = [100.0]
    monkeypatch.setattr(phase_spend, "monotonic", lambda: tick[0])
    phase = PhaseSpend(str(policy))
    phase.operation_deadline = 101.0
    attempt = phase.reserve(MODEL, 80_000)
    tick[0] = 102.0
    phase.settle(attempt, "0.00004", "gen-first")
    with pytest.raises(PhaseAdmissionExpired):
        phase.reserve(MODEL, 80_000)
    assert phase.report()["billed_usd"] == 0.00004
    assert phase.report()["by_route"][0]["attempts"] == 1


def reply(cost, **fields):
    return HTTPResponse(
        status=200,
        headers={},
        body={
            "id": "gen-fixture",
            "provider": "Host",
            "model": MODEL,
            "choices": [{"message": {"role": "assistant", "content": "sample"}}],
            "usage": {
                "cost": cost,
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
            **fields,
        },
    )


def chat(c):
    return c.chat(
        model=MODEL, max_tokens=100, messages=[{"role": "user", "content": "sample"}]
    )


def test_concurrent_reservations_and_restarted_client(policy):
    entered, release = Event(), Event()

    def transport(*args):
        entered.set()
        assert release.wait(5)
        return reply(0.0004)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(chat, client(policy, transport))
        assert entered.wait(5)
        try:
            with pytest.raises(PhaseSpendError, match="reservation"):
                chat(
                    client(
                        policy, lambda *args: pytest.fail("over-limit call dispatched")
                    )
                )
        finally:
            release.set()
        future.result()
    with pytest.raises(PhaseSpendError, match="reservation"):
        chat(client(policy, lambda *args: pytest.fail("new client reset the balance")))


@pytest.mark.parametrize("unknown", ["timeout", "missing-cost", "negative-cost"])
def test_ambiguous_charge_stops_retries_and_other_clients(policy, unknown):
    calls = []

    def transport(*args):
        calls.append(args)
        if unknown == "timeout":
            raise TimeoutError()
        return reply(None if unknown == "missing-cost" else -1)

    with pytest.raises(PhaseSpendError, match="billing review"):
        chat(client(policy, transport))
    with pytest.raises(PhaseSpendError, match="unresolved charge"):
        chat(client(policy, transport))
    assert len(calls) == 1


@pytest.mark.parametrize("header_id", ["gen-header-fixture", None])
def test_post_body_timeout_preserves_observed_generation_without_retry(policy, monkeypatch, header_id):
    import sqlite3
    from unittest.mock import MagicMock

    response = MagicMock()
    response.status = 200
    response.headers = {"X-Request-ID": "unrelated-request-id"}
    if header_id is not None:
        response.headers["X-Generation-ID"] = header_id
    response.__enter__.return_value = response
    ledger = policy.parent / "phase.sqlite3"

    def time_out():
        # An independent reader can recover the real header even before the body read ends.
        with sqlite3.connect(ledger) as db:
            assert db.execute("SELECT status,generation FROM attempts").fetchall() == [("pending", header_id)]
        raise TimeoutError("inference body read timed out")

    response.read.side_effect = time_out
    opener = MagicMock()
    opener.open.return_value = response
    monkeypatch.setattr("urllib.request.build_opener", lambda *handlers: opener)
    c = client(policy, None)
    with pytest.raises(PhaseSpendError, match="inference body read timed out"):
        chat(c)
    with pytest.raises(PhaseSpendError, match="unresolved charge"):
        chat(client(policy, None))
    assert opener.open.call_count == 1
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT status,generation,billed,receipt_usd FROM attempts").fetchall() == [
            ("unknown", header_id, None, None)
        ]
    assert c.phase_spend.report()["outstanding_usd"] > 0
    if header_id is not None:
        c.phase_spend.settle(1, "0.0004", None)
        with sqlite3.connect(ledger) as db:
            assert db.execute("SELECT status,generation,receipt_usd FROM attempts").fetchone() == (
                "settled", header_id, "0.0004"
            )


def test_connect_timeout_releases_only_the_unsent_reservation(policy):
    import sqlite3
    outcomes = iter([OpenRouterConnectTimeout(), reply(0.0004)])

    def transport(method, *args):
        if method == "GET":
            return HTTPResponse(status=200, body={"data": []}, headers={})
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    chat(client(policy, transport))
    with sqlite3.connect(policy.parent / "phase.sqlite3") as db:
        rows = db.execute("SELECT status,billed,generation FROM attempts ORDER BY id").fetchall()
    assert rows == [("settled", 0, None), ("settled", 400000, "gen-fixture")]


def test_https_connection_separates_handshake_from_inference_timeout(monkeypatch):
    import http.client
    from unittest.mock import Mock
    from organon.labos.openrouter import _TimedHTTPSConnection

    conn = _TimedHTTPSConnection("localhost", timeout=1800)
    def connect(connection):
        assert connection.timeout == 30
        connection.sock = Mock()
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", connect)
    conn.connect()
    conn.sock.settimeout.assert_called_once_with(1800)
    assert conn.timeout == 1800
    def timeout(connection):
        raise TimeoutError("handshake")
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", timeout)
    with pytest.raises(OpenRouterConnectTimeout):
        conn.connect()


def test_retry_with_explicit_receipt_gets_a_new_reservation(policy):
    calls = []

    def transport(*args):
        calls.append(args)
        return reply(0.0004, error={"code": 503, "message": "unavailable"})

    with pytest.raises(PhaseSpendError, match="reservation"):
        chat(client(policy, transport))
    assert len(calls) == 1


@pytest.mark.parametrize("structured", [True, False])
def test_rate_limit_receipt_and_unknown_gateway_response(policy, structured):
    attempts = []

    def transport(method, url, *args):
        attempts.append(url)
        if len(attempts) == 1:
            body = '{"error":{"code":429}}' if structured else "gateway interrupted"
            raise OpenRouterHTTPError(429, url, body)
        return reply(0.0001)

    c = client(policy, transport)
    if structured:
        chat(c)
        report = c.phase_spend.report()
        assert report["billed_usd"] == 0.0001
        assert report["by_route"][0]["attempts"] == 2
    else:
        with pytest.raises(PhaseSpendError, match="billing review"):
            chat(c)
        assert len(attempts) == 1
        assert c.phase_spend.report()["outstanding_usd"] > 0


def test_hosted_transport_rates_are_independent_of_local_profile(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[model]\ngeneration_tokens_per_second = 1\nprefill_tokens_per_second = 2\n"
        "[openrouter]\ntimeout_seconds = 100\ngeneration_tokens_per_second = 16\n"
        "prefill_tokens_per_second = 200\n"
    )
    c = OpenRouterClient(api_key="fixture", settings=OpenRouterSettings.from_config_file(path))
    assert c.reachable_completion_tokens(2000) == 1440
    assert c.transport_budget(2000)["worst_case_prefill_seconds"] == 10
    path.write_text("[model]\ngeneration_tokens_per_second = 1\n")
    c = OpenRouterClient(api_key="fixture", settings=OpenRouterSettings.from_config_file(path))
    assert c.reachable_completion_tokens(2000) is None


def test_repeated_samples_reach_exact_pin_without_response_replay(policy):
    outbound = []

    def transport(method, url, payload, headers, timeout):
        if method == "POST":
            outbound.append((payload, headers))
        else:
            return HTTPResponse(status=200, headers={}, body={"data": []})
        return reply(0.00001)

    c = client(policy, transport)
    assert c.settings.prompt_cache and c.cache_policy.enabled
    assert c.local_cache is None
    chat(c)
    chat(c)
    assert len(outbound) == 2
    for payload, headers in outbound:
        assert headers["X-OpenRouter-Cache"] == "false"
        assert payload["provider"]["only"] == [PIN]
        assert payload["provider"]["allow_fallbacks"] is False
        assert payload["provider"]["max_price"] == {
            "prompt": 1,
            "completion": 2,
            "request": 0,
        }


@pytest.mark.parametrize("changed", [{"model": "alias"}, {"provider": "Different host"}, {"provider": None}])
def test_phase_rejects_wrong_route_after_recording_actual_cost(policy, changed):
    c = client(policy, lambda *args: reply(0.0001, **changed))
    with pytest.raises(PhaseSpendError, match="model and provider"):
        chat(c)
    assert c.phase_spend.report()["billed_usd"] == 0.0001


def test_interruption_and_explicit_receipt_reconciliation(policy):
    program = (
        "from organon.labos.phase_spend import PhaseSpend; import os,sys; "
        "PhaseSpend(sys.argv[1]).reserve('lab/model', 1200000); os._exit(13)"
    )
    process = subprocess.run([sys.executable, "-c", program, str(policy)], check=False)
    assert process.returncode == 13
    phase = PhaseSpend(str(policy))
    with pytest.raises(PhaseSpendError, match="interrupted"):
        phase.reserve(MODEL, 1)
    phase.settle(1, "0.0004", "gen-reconciled")
    assert phase.report()["billed_usd"] == 0.0004
    with pytest.raises(PhaseSpendError, match="reservation"):
        phase.reserve(MODEL, 1200000)


def test_neon_prices_text_and_thinking_and_rejects_audio(policy):
    model = "google/gemini-4-neon"
    data = json.loads(policy.read_text())
    data["routes"][model] = data["routes"].pop(MODEL)
    policy.write_text(json.dumps(data))
    catalog = policy.parent / "catalog.json"
    record = json.loads(catalog.read_text())
    record["data"]["id"] = model
    prices = record["data"]["endpoints"][0]["pricing"]
    prices.update(internal_reasoning=prices["completion"], audio="0.5", web_search="1.0")
    catalog.write_text(json.dumps(record))
    c = client(policy, lambda *args: pytest.fail("unexpected dispatch"))
    request = {"model": model, "max_tokens": 100, "provider": {"only": [PIN]},
               "messages": [{"role": "user", "content": "hello"}]}
    _, nanos = c.phase_spend.price_request(request)
    assert nanos == 1_200_000
    request["messages"][0]["audio"] = {"id": "sample"}
    with pytest.raises(PhaseSpendError, match="text inputs"):
        c.phase_spend.price_request(request)
    prices["internal_reasoning"] = "0.001"
    catalog.write_text(json.dumps(record))
    with pytest.raises(PhaseSpendError, match="thinking price"):
        client(policy, lambda *args: pytest.fail("unexpected dispatch"))

def test_batch_and_unpriced_features_fail_before_dispatch(policy):
    c = client(policy, lambda *args: pytest.fail("unsupported request dispatched"))
    with pytest.raises(PhaseSpendError, match="synchronous chat"):
        c.create_batch(endpoint="/v1/chat/completions", model=MODEL, requests=[{}])
    with pytest.raises(PhaseSpendError, match="unsupported fields"):
        c.chat(
            model=MODEL,
            max_tokens=100,
            messages=[{"role": "user", "content": "sample"}],
            extra={"plugins": [{"id": "web"}]},
        )


def test_missing_or_changed_policy_fails_closed(policy):
    PhaseSpend(str(policy))
    config = json.loads(policy.read_text())
    config["limit_usd"] = 1
    policy.write_text(json.dumps(config))
    with pytest.raises(PhaseSpendError, match="existing ledger"):
        PhaseSpend(str(policy))


@pytest.mark.parametrize("response_fields", [{"service_tier": "default"}, {}])
def test_flex_tier_uses_verified_catalog_and_requires_confirmation(policy, response_fields):
    catalog_path = policy.parent / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    catalog["data"]["endpoints"][0]["service_tier"] = "flex"
    catalog_path.write_text(json.dumps(catalog))
    with pytest.raises(PhaseSpendError, match="tier disagrees"):
        PhaseSpend(str(policy))

    rules = json.loads(policy.read_text())
    rules["routes"][MODEL]["service_tier"] = "flex"
    policy.write_text(json.dumps(rules))

    def transport(method, url, payload, headers, timeout):
        assert payload["service_tier"] == "flex"
        assert payload["provider"]["only"] == [PIN]
        assert payload["provider"]["allow_fallbacks"] is False
        return reply(0.0001, **response_fields)

    c = client(policy, transport)
    with pytest.raises(PhaseSpendError, match="confirm the requested service tier"):
        chat(c)
    assert c.phase_spend.report()["billed_usd"] == 0.0001


def test_scheduled_pin_waits_through_peak_and_reserves_peak_rates(policy):
    from datetime import datetime

    catalog_path = policy.parent / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    ep = catalog["data"]["endpoints"][0]
    days = [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    ep["pricing"]["overrides"] = [
        {
            "utc_days": days,
            "utc_start": 0,
            "utc_end": 100,
            "prompt": "0.000001",
            "completion": "0.000002",
        },
        {
            "utc_days": days,
            "utc_start": 100,
            "utc_end": 400,
            "prompt": "0.000002",
            "completion": "0.000004",
        },
        {
            "utc_days": days,
            "utc_start": 400,
            "utc_end": 0,
            "prompt": "0.000001",
            "completion": "0.000002",
        },
    ]
    catalog_path.write_text(json.dumps(catalog))
    with pytest.raises(PhaseSpendError, match="explicit off-peak ceilings"):
        PhaseSpend(str(policy))
    rules = json.loads(policy.read_text())
    rules["routes"][MODEL]["off_peak_max_per_million"] = {
        "prompt": "1",
        "completion": "2",
    }
    policy.write_text(json.dumps(rules))
    phase = PhaseSpend(str(policy))

    def delay_at(day, hour, minute):
        return phase.dispatch_delay(
            MODEL, 1800, datetime(2026, 11, day, hour, minute, tzinfo=UTC)
        )

    assert delay_at(30, 0, 20) == 0
    assert delay_at(30, 0, 50) == 3 * 3600 + 600
    assert delay_at(30, 3, 30) == 1800
    assert delay_at(30, 4, 0) == 0
    assert delay_at(29, 23, 55) == 0  # Sunday runs may span midnight.
    wire, reserve = phase.price_request(
        {"model": MODEL, "provider": {"only": [PIN]}, "messages": [], "max_tokens": 100}
    )
    assert reserve == 2_400_000
    assert wire["provider"]["max_price"] == {"prompt": 1, "completion": 2, "request": 0}
    ep["pricing"]["overrides"].pop()
    catalog_path.write_text(json.dumps(catalog))
    with pytest.raises(PhaseSpendError, match="overlapping or missing"):
        PhaseSpend(str(policy))


@pytest.mark.parametrize("http_error", [True, False])
@pytest.mark.parametrize("headroom", [True, False])
def test_transient_error_without_receipt_retains_reservation(policy, http_error, headroom):
    if headroom:
        config = json.loads(policy.read_text())
        config["limit_usd"] = "0.01"
        policy.write_text(json.dumps(config))
    attempts = []

    def transport(method, url, *args):
        if method == "GET":
            return HTTPResponse(200, {"data": []}, {})
        attempts.append(url)
        if len(attempts) == 1:
            if http_error:
                raise OpenRouterHTTPError(521, url, "upstream unavailable", generation_id="gen-first")
            return HTTPResponse(200, {"error": {"code": 503}}, {"x-generation-id": "gen-first"})
        return reply(0.0001)

    c = client(policy, transport)
    if headroom:
        chat(c)
    else:
        with pytest.raises(PhaseSpendError, match="reservation"):
            chat(c)
    report = c.phase_spend.report()
    assert len(attempts) == (2 if headroom else 1)
    assert report["outstanding_usd"] > 0
    assert report["billed_usd"] == (0.0001 if headroom else 0)
    assert any(row["status"] == "retry_hold" for row in report["by_route"])
    c.phase_spend.settle(1, "0.0002", "gen-first")
    assert c.phase_spend.report()["outstanding_usd"] == 0


def test_one_authorized_prior_unknown_remains_fully_reserved(policy):
    ledger = PhaseSpend(str(policy))
    first = ledger.reserve(MODEL, 1_000_000)
    ledger.unknown(first)
    with pytest.raises(PhaseSpendError, match="unresolved"):
        ledger.reserve(MODEL, 1)
    ledger.retained_unknown_attempt = first
    with pytest.raises(PhaseSpendError, match="exceed"):
        ledger.reserve(MODEL, 500_001)
    second = ledger.reserve(MODEL, 500_000)
    ledger.unknown(second)
    with pytest.raises(PhaseSpendError, match="unresolved"):
        ledger.reserve(MODEL, 1)


def test_two_named_holds_reduce_headroom_and_a_new_unknown_stops_dispatch(policy):
    ledger = PhaseSpend(str(policy))
    first = ledger.reserve(MODEL, 400_000)
    second = ledger.reserve(MODEL, 400_000)
    for attempt in (first, second):
        ledger.unknown(attempt)
    ledger.retained_unknown_attempts = (first,)
    with pytest.raises(PhaseSpendError, match="unresolved"):
        ledger.reserve(MODEL, 1)
    ledger.retained_unknown_attempts = (first, second)
    with pytest.raises(PhaseSpendError, match="exceed"):
        ledger.reserve(MODEL, 700_001)
    third = ledger.reserve(MODEL, 600_000)
    ledger.unknown(third)
    with pytest.raises(PhaseSpendError, match="unresolved"):
        ledger.reserve(MODEL, 1)


def test_sol_prompt_length_tiers_and_web_search_exclusion(tmp_path):
    sol_model = "openai/gpt-6.2-sol"
    catalog = {
        "data": {
            "id": sol_model,
            "endpoints": [
                {
                    "tag": "openai",
                    "provider_name": "OpenAI",
                    "context_length": 1_050_000,
                    "max_completion_tokens": 128_000,
                    "service_tier": None,
                    "pricing": {
                        "prompt": "0.000002",
                        "completion": "0.00001",
                        "input_cache_read": "0.0000001",
                        "input_cache_write": "0.0000025",
                        "web_search": "0.01",
                        "overrides": [
                            {
                                "min_prompt_tokens": 272_000,
                                "prompt": "0.000004",
                                "completion": "0.000015",
                                "input_cache_read": "0.0000002",
                                "input_cache_write": "0.000005",
                            }
                        ],
                    },
                }
            ],
        }
    }
    (tmp_path / "sol-catalog.json").write_text(json.dumps(catalog))
    policy_path = tmp_path / "sol-policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "ledger": "sol.sqlite3",
                "limit_usd": "100",
                "routes": {sol_model: {"pin": "openai", "catalog": "sol-catalog.json"}},
            }
        )
    )
    ledger = PhaseSpend(str(policy_path))
    # Bounded 128k request reserves at base (<272k) rates: $2.50/M input write + $10/M output.
    assert ledger.request_reservation(sol_model, 128_000, 16_000) == 480_000_000
    # Unbounded native 1.05M request reserves at >=272k tier rates: $5.00/M input write + $15/M output.
    assert ledger.request_reservation(sol_model, 1_050_000, 16_000) == 5_490_000_000
    # Audio inputs remain rejected on Sol's text-only priced path.
    with pytest.raises(PhaseSpendError, match="text inputs only"):
        ledger.price_request(
            {
                "model": sol_model,
                "max_tokens": 100,
                "provider": {"only": ["openai"]},
                "messages": [{"role": "user", "content": "hi", "audio": {"data": "x"}}],
            }
        )
    # Unknown supplemental fee inside a prompt-length override still fails closed.
    catalog["data"]["endpoints"][0]["pricing"]["overrides"][0]["mystery_fee"] = "0.01"
    (tmp_path / "sol-catalog-bad.json").write_text(json.dumps(catalog))
    bad_policy = tmp_path / "sol-policy-bad.json"
    bad_policy.write_text(
        json.dumps(
            {
                "ledger": "sol-bad.sqlite3",
                "limit_usd": "100",
                "routes": {sol_model: {"pin": "openai", "catalog": "sol-catalog-bad.json"}},
            }
        )
    )
    with pytest.raises(PhaseSpendError, match="unpriced supplemental fees"):
        PhaseSpend(str(bad_policy))


def test_sol_prompt_estimate_strips_encrypted_reasoning_blobs():
    from organon.prompt_count import SOL, count_rendered_prompt

    base_wire = {
        "model": SOL,
        "messages": [
            {"role": "user", "content": "Transport qualification only."},
            {"role": "assistant", "content": "ready"},
        ],
        "provider": {"only": ["openai"], "allow_fallbacks": False, "require_parameters": True},
        "reasoning": {"effort": "medium"},
    }
    encrypted_wire = {
        **base_wire,
        "messages": [
            base_wire["messages"][0],
            {
                "role": "assistant",
                "content": "ready",
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "format": "openai-responses-v1", "data": "A" * 4000}
                ],
            },
        ],
    }
    base_count = count_rendered_prompt(base_wire, backend="openrouter", base_url="https://openrouter.ai/api/v1")
    enc_count = count_rendered_prompt(encrypted_wire, backend="openrouter", base_url="https://openrouter.ai/api/v1")
    assert base_count == enc_count and base_count > 0


def test_prompt_based_reservation_scales_with_built_prompt(tmp_path):
    model = "google/gemini-4-hydrogen"
    pin = "google-ai-studio/flex"
    catalog = {
        "data": {
            "id": model,
            "endpoints": [
                {
                    "tag": pin,
                    "provider_name": "Google AI Studio",
                    "service_tier": "flex",
                    "context_length": 1_048_576,
                    "max_completion_tokens": 943_718,
                    "pricing": {
                        "prompt": "0.00000075",
                        "completion": "0.00000375",
                        "internal_reasoning": "0.00000375",
                    },
                }
            ],
        }
    }
    (tmp_path / "h2-catalog.json").write_text(json.dumps(catalog))
    policy_path = tmp_path / "h2-policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "ledger": "h2.sqlite3",
                "limit_usd": "10.00",
                "routes": {model: {"pin": pin, "service_tier": "flex", "catalog": "h2-catalog.json"}},
            }
        )
    )
    reserved_amounts = []

    def transport(method, url, payload, *args, **kwargs):
        return HTTPResponse(
            status=200,
            headers={},
            body={
                "id": "gen-h2",
                "provider": "Google AI Studio",
                "model": model,
                "service_tier": "flex",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {
                    "cost": 0.005,
                    "prompt_tokens": 5000,
                    "completion_tokens": 100,
                    "total_tokens": 5100,
                },
            },
        )

    c = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(pin,),
            allow_fallbacks=False,
            phase_spend_policy=str(policy_path),
            local_cache_dir=str(tmp_path / "unused-cache"),
            prompt_based_reservation=True,
        ),
        transport=transport,
        sleep=lambda _: None,
    )
    short_text = "x " * 7000  # ~14k bytes -> ~4.8k est tokens -> ~6.9k bounded input -> ~$0.013 with 2048 out
    long_text = "x " * 115000  # ~230k bytes -> ~79k est tokens -> ~95k bounded input -> ~$0.079 with 2048 out
    for text in (short_text, long_text):
        c.chat(model=model, max_tokens=2048, messages=[{"role": "user", "content": text}])
    import sqlite3
    with sqlite3.connect(c.phase_spend.path) as db:
        reserved_amounts = [r[0] for r in db.execute("SELECT reserved FROM attempts ORDER BY id").fetchall()]
    assert len(reserved_amounts) == 2
    # Short (~5k tok) reserves ~0.013 USD, way under native $0.794112 (794_112_000 nanos)
    assert 10_000_000 <= reserved_amounts[0] <= 25_000_000
    # Long (~80k tok) reserves proportionally more (~0.079 USD) while still well below native $0.794112
    assert reserved_amounts[0] < reserved_amounts[1] < 150_000_000

