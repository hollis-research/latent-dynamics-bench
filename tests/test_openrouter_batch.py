from __future__ import annotations

from typing import Any


from organon.labos import OpenRouterClient, OpenRouterSettings
from organon.labos.openrouter import HTTPResponse
from test_openrouter import _catalogue


MODEL = "anthropic/claude-sonnet-4.6"


def test_batch_body_serialises_endpoint_before_requests() -> None:
    """The API requires `endpoint` to precede `requests` in the JSON body."""

    sent: dict[str, Any] = {}

    def transport(method, url, payload, headers, timeout):
        if url.endswith("/models"):
            return HTTPResponse(200, _catalogue(), {})
        if url.endswith("/batches"):
            sent["order"] = list(payload)
            sent["url"] = url
            return HTTPResponse(200, {"id": "b1", "status": "completed", "results": []}, {})
        raise AssertionError(f"unexpected url {url}")

    client = OpenRouterClient(
        api_key="test-key", settings=OpenRouterSettings(), transport=transport
    )
    client.create_batch(
        endpoint="/v1/chat/completions",
        model=MODEL,
        requests=[{"custom_id": "a", "body": {"messages": []}}],
    )
    assert sent["order"].index("endpoint") < sent["order"].index("requests")
    assert sent["url"] == "https://openrouter.ai/api/beta/batches"


# --------------------------------------------------------------------------- #
# Client integration
# --------------------------------------------------------------------------- #
