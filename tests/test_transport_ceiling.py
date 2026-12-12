"""The per-response token ceiling has to be one the transport can deliver.

Seed 1702 is the measurement behind this file.  The local 27B ran with a
declared `max_completion_tokens` of 64,000 against a 900-second transport while
generating 10.2 tokens per second, so the declared ceiling sat seven times out
of reach and the socket was the real one.  When the director entered a runaway
reasoning trace the request produced 9,110 tokens and was cut off; three
identical retries produced 9,196, 9,279 and 9,136 and were cut off in turn; and
after an hour the campaign was recorded as aborted at 4.8% of budget.  Nothing
about the entrant caused that.

Two separate defects, tested separately below: a ceiling beyond transport reach
is a campaign kill rather than a ceiling, and a read timeout on a single-tenant
local server is not the transient fault that retry logic assumes.
"""

from __future__ import annotations

import socket
import urllib.error

import pytest

from organon.config import load_config
from organon.labos import LMStudioClient
from organon.labos.lmstudio import LMStudioUnavailable


def _client(**kwargs) -> LMStudioClient:
    kwargs.setdefault("transport", lambda *args, **kw: {})
    kwargs.setdefault("sleep", lambda _seconds: None)
    return LMStudioClient(**kwargs)


def test_a_declared_ceiling_is_derated_to_what_the_socket_can_carry() -> None:
    client = _client(
        timeout=1800.0,
        generation_tokens_per_second=8.0,
        prefill_tokens_per_second=99.0,
    )
    assert client.reachable_completion_tokens(80_896) == 7862

    # The number that matters: below the ~9,180 tokens each of the four
    # stalled attempts actually reached, and above the 5,630-token turn that
    # was the largest one to succeed on this backend.  The pathology gets
    # truncated; nothing that worked does.
    assert client.reachable_completion_tokens(80_896) < 9110
    assert client.reachable_completion_tokens(80_896) > 5630


def test_the_ceiling_leaves_room_for_worst_case_prefill() -> None:
    """The second seed-1702 abort, as a regression.

    Sizing the ceiling against the decode rate alone is what made the first
    fix insufficient: prompt processing normally exceeded 1,000 tok/s but
    collapsed to 99 on a cold cache, so 598 s and 640 s went to prefill before
    a token was decoded and both requests were cut off well short of the cap.
    A longer prompt must therefore buy a smaller ceiling, and the whole
    request has to fit the timeout at the worst rates on both halves.
    """

    client = _client(
        timeout=1800.0,
        generation_tokens_per_second=8.0,
        prefill_tokens_per_second=99.0,
    )
    short = client.reachable_completion_tokens(8_000)
    long = client.reachable_completion_tokens(80_896)
    assert short > long

    budget = client.transport_budget(80_896)
    assert budget["worst_case_prefill_seconds"] == 817.1
    worst_case = (
        budget["worst_case_prefill_seconds"] + long / 8.0
    )
    assert worst_case <= 1800.0

    # A prompt so long that prefill alone would exhaust the window yields a
    # floor rather than a negative ceiling; the request is doomed either way,
    # but it must not be doomed by arithmetic here.
    assert client.reachable_completion_tokens(10_000_000) == 1


def test_a_backend_that_declares_no_rate_keeps_its_declared_ceiling() -> None:
    """The hosted arm must not inherit the local arm's derating.

    `max_completion_tokens` is shared config; the rate and the timeout are
    per-transport.  A client that does not know its own sustained rate reports
    no reachable ceiling, and the caller leaves the declared cap alone - so
    capping the local arm cannot quietly cap Flash too.
    """

    assert _client(timeout=180.0).reachable_completion_tokens(80_896) is None
    assert (
        _client(timeout=180.0, generation_tokens_per_second=0.0)
        .reachable_completion_tokens(80_896)
        is None
    )


def test_the_shipped_local_configuration_is_internally_consistent() -> None:
    config = load_config()
    client = _client(
        timeout=config.model.timeout_seconds,
        generation_tokens_per_second=config.model.generation_tokens_per_second,
        prefill_tokens_per_second=config.model.prefill_tokens_per_second,
    )
    context = 80_896  # the window the local 27B actually reports
    reachable = client.reachable_completion_tokens(context)
    assert reachable is not None
    effective = min(config.model.max_completion_tokens, reachable)
    # Whatever the three are set to, one request at the worst rates on both
    # halves must fit the timeout.  That is the property seed 1702 violated
    # twice: once because prefill was ignored, once because it was modelled at
    # its median instead of its floor.
    prefill = context / config.model.prefill_tokens_per_second
    decode = effective / config.model.generation_tokens_per_second
    assert prefill + decode <= config.model.timeout_seconds


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        socket.timeout("timed out"),
        urllib.error.URLError(socket.timeout("timed out")),
        urllib.error.URLError("timed out"),
    ],
)
def test_a_timeout_is_not_replayed_three_more_times(error) -> None:
    """One hour of identical runaways is not a retry policy.

    Nothing came back because the model is still generating, so replaying the
    same prompt mostly buys the same runaway at the same price.  Timeouts get
    their own budget, well short of the connection-fault budget.
    """

    attempts = 0

    def transport(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise error

    client = _client(transport=transport, max_retries=3, timeout_retries=1)
    with pytest.raises(LMStudioUnavailable) as excinfo:
        client._request_json("POST", "http://localhost:1234/v1/chat/completions", {})
    assert attempts == 2
    assert "after 2 attempts" in str(excinfo.value)


def test_a_connection_fault_still_gets_the_full_retry_budget() -> None:
    """The narrowing is specific to timeouts and must not touch the rest.

    A refused connection is the transient fault retry was written for - LM
    Studio restarting, a model still loading - and backing that off to two
    attempts would trade one failure mode for another.
    """

    attempts = 0

    def transport(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise ConnectionRefusedError("connection refused")

    client = _client(transport=transport, max_retries=3, timeout_retries=1)
    with pytest.raises(LMStudioUnavailable) as excinfo:
        client._request_json("POST", "http://localhost:1234/v1/chat/completions", {})
    assert attempts == 4
    assert "after 4 attempts" in str(excinfo.value)


def test_a_timeout_that_clears_on_the_retry_still_succeeds() -> None:
    """Narrowing the budget must not remove the retry, only bound it."""

    attempts = 0

    def transport(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("timed out")
        return {"ok": True}

    client = _client(transport=transport, max_retries=3, timeout_retries=1)
    assert client._request_json("GET", "http://localhost:1234/v1/models") == {"ok": True}
    assert attempts == 2
