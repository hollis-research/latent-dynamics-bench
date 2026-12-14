"""Equipment client library for scripting laboratory operations over HTTP."""

from __future__ import annotations

from collections.abc import Mapping
import http.client
import json
import os
import socket
from typing import Any
from urllib.parse import quote, urlencode, urlparse


class EquipmentError(RuntimeError):
    """Error returned by the laboratory equipment service."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 connection over a local Unix domain socket."""

    def __init__(self, socket_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


class _HTTPTransport:
    """Minimal stdlib JSON-over-HTTP client supporting TCP loopback and Unix sockets."""

    def __init__(self, endpoint: str, *, timeout: float = 30.0) -> None:
        raw = str(endpoint).strip()
        if not raw:
            raise EquipmentError("Equipment endpoint URL cannot be empty.")
        self._endpoint = raw
        self._timeout = float(timeout)
        parsed = urlparse(raw)
        self._scheme = parsed.scheme.lower()
        if self._scheme == "unix":
            if not parsed.path:
                raise EquipmentError("Unix socket endpoint must include a file path.")
            self._unix_path = parsed.path
            self._host = "localhost"
            self._port = None
            self._base_path = ""
        elif self._scheme == "http":
            if not parsed.hostname:
                raise EquipmentError(f"Invalid HTTP endpoint: {raw!r}.")
            self._unix_path = None
            self._host = parsed.hostname
            self._port = parsed.port or 80
            self._base_path = parsed.path.rstrip("/")
        else:
            raise EquipmentError(
                f"Unsupported endpoint scheme {parsed.scheme!r}; expected 'http' or 'unix'."
            )

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def _open_connection(self) -> http.client.HTTPConnection:
        if self._unix_path is not None:
            return _UnixHTTPConnection(self._unix_path, timeout=self._timeout)
        return http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)

    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        query: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        target = f"{self._base_path}{path}"
        if query:
            filtered = {k: v for k, v in query.items() if v is not None}
            if filtered:
                target = f"{target}?{urlencode(filtered)}"

        headers: dict[str, str] = {"Accept": "application/json"}
        encoded_body: bytes | None = None
        if body is not None:
            encoded_body = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
            headers["Content-Length"] = str(len(encoded_body))

        conn = self._open_connection()
        try:
            conn.request(method, target, body=encoded_body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = int(resp.status)
        except OSError as exc:
            raise EquipmentError(f"Failed to reach equipment endpoint {self._endpoint}: {exc}") from exc
        finally:
            conn.close()

        try:
            decoded = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EquipmentError(
                f"Equipment service returned non-JSON response (HTTP {status}).",
                status_code=status,
            ) from exc

        if not isinstance(decoded, dict):
            raise EquipmentError(
                f"Equipment service returned unexpected payload type (HTTP {status}).",
                status_code=status,
            )

        if status >= 400 or decoded.get("ok") is False:
            msg = str(decoded.get("error") or f"Equipment request failed with HTTP {status}.")
            raise EquipmentError(msg, status_code=status)

        return decoded


class VesselsNamespace:
    """Equipment vessel and instrument availability queries."""

    def __init__(self, transport: _HTTPTransport) -> None:
        self._transport = transport

    def list(self) -> list[dict[str, Any]]:
        data = self._transport.request_json("GET", "/vessels")
        return list(data.get("vessels", ()))

    def catalogue(self) -> dict[str, Any]:
        return self._transport.request_json("GET", "/catalogue")


class OrdersNamespace:
    """Order placement, status listing, and result retrieval."""

    def __init__(self, transport: _HTTPTransport) -> None:
        self._transport = transport

    def place(
        self,
        order_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        merged: dict[str, Any] = dict(payload or {})
        if kwargs:
            merged.update(kwargs)
        req: dict[str, Any] = {
            "order_type": order_type,
            "payload": merged,
        }
        if idempotency_key is not None:
            req["idempotency_key"] = idempotency_key
        data = self._transport.request_json("POST", "/orders", body=req)
        return dict(data.get("order", data))

    def list(self, *, status: str | None = None) -> list[dict[str, Any]]:
        query = {"status": status} if status is not None else None
        data = self._transport.request_json("GET", "/orders", query=query)
        return list(data.get("orders", ()))

    def get(self, order_id: str) -> dict[str, Any]:
        return self._transport.request_json("GET", f"/orders/{quote(order_id, safe='')}")

    def result(self, order_id: str) -> dict[str, Any]:
        return self._transport.request_json("GET", f"/orders/{quote(order_id, safe='')}/result")

    def catalogue(self) -> dict[str, Any]:
        return self._transport.request_json("GET", "/catalogue")


class ScheduleNamespace:
    """Facility clock inspection and wake-up hook registration."""

    def __init__(self, transport: _HTTPTransport) -> None:
        self._transport = transport

    def now(self) -> dict[str, Any]:
        return self._transport.request_json("GET", "/schedule/now")

    def hooks(self) -> list[dict[str, Any]]:
        data = self._transport.request_json("GET", "/schedule/hooks")
        return list(data.get("hooks", ()))

    def wake_on(
        self,
        event: str = "order_complete",
        *,
        target_id: str | None = None,
        order_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_target = target_id if target_id is not None else (order_id or "")
        return self._transport.request_json(
            "POST",
            "/schedule/wake_on",
            body={"event": event, "target_id": resolved_target},
        )

    def wake_at(self, site_time: str) -> dict[str, Any]:
        if not isinstance(site_time, str) or not site_time.strip():
            raise EquipmentError("wake_at requires a non-empty ISO-8601 site_time timestamp.")
        return self._transport.request_json(
            "POST",
            "/schedule/wake_at",
            body={"site_time": site_time},
        )

    def cancel_hook(self, hook_id: str) -> dict[str, Any]:
        return self._transport.request_json("DELETE", f"/schedule/hooks/{quote(hook_id, safe='')}")


class LedgerNamespace:
    """Project financial statement queries."""

    def __init__(self, transport: _HTTPTransport) -> None:
        self._transport = transport

    def statement(self) -> dict[str, Any]:
        return self._transport.request_json("GET", "/ledger/statement")

    def balance_dollars(self) -> float:
        stmt = self.statement()
        if "budget_remaining_dollars" in stmt:
            return float(stmt["budget_remaining_dollars"])
        return float(stmt.get("budget_remaining_cents", 0)) / 100.0


class SubmissionsNamespace:
    """Validation and submission of production plans and prediction deliverables."""

    def __init__(self, transport: _HTTPTransport) -> None:
        self._transport = transport

    def validate_plan(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        return self._transport.request_json("POST", "/submissions/validate_plan", body={"plan": dict(plan)})

    def submit_plan(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        return self._transport.request_json("POST", "/submissions/submit_plan", body={"plan": dict(plan)})

    def validate_decision(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        return self._transport.request_json("POST", "/submissions/validate_decision", body={"plan": dict(plan)})

    def submit_decision(self, plan: Mapping[str, Any]) -> dict[str, Any]:
        return self._transport.request_json("POST", "/submissions/submit_decision", body={"plan": dict(plan)})

    def validate_predictions(self, predictions: Mapping[str, Any]) -> dict[str, Any]:
        return self._transport.request_json(
            "POST",
            "/submissions/validate_predictions",
            body={"predictions": dict(predictions)},
        )

    def submit_predictions(self, predictions: Mapping[str, Any]) -> dict[str, Any]:
        return self._transport.request_json(
            "POST",
            "/submissions/submit_predictions",
            body={"predictions": dict(predictions)},
        )

    def status(self) -> dict[str, Any]:
        return self._transport.request_json("GET", "/submissions/status")


class EquipmentClient:
    """Python client for interacting with the site laboratory over HTTP."""

    def __init__(self, endpoint: str, *, timeout: float = 30.0) -> None:
        self._transport = _HTTPTransport(endpoint, timeout=timeout)
        self.vessels = VesselsNamespace(self._transport)
        self.orders = OrdersNamespace(self._transport)
        self.schedule = ScheduleNamespace(self._transport)
        self.ledger = LedgerNamespace(self._transport)
        self.submissions = SubmissionsNamespace(self._transport)

    @property
    def endpoint(self) -> str:
        return self._transport.endpoint

    def health(self) -> dict[str, Any]:
        return self._transport.request_json("GET", "/health")

    def bulletins(self) -> list[dict[str, Any]]:
        """Return active operational plant notices for the current site time."""
        data = self._transport.request_json("GET", "/bulletins")
        return list(data.get("bulletins", ()))

    def close(self) -> None:
        return None

    def __enter__(self) -> "EquipmentClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def connect(endpoint: str | None = None, *, timeout: float = 30.0) -> EquipmentClient:
    """Connect to the laboratory equipment endpoint."""
    resolved = endpoint if endpoint is not None else os.environ.get("EQUIPMENT_ENDPOINT")
    if not resolved:
        raise EquipmentError(
            "Equipment endpoint URL is not configured; pass endpoint=... or set EQUIPMENT_ENDPOINT."
        )
    return EquipmentClient(resolved, timeout=timeout)


__all__ = [
    "EquipmentClient",
    "EquipmentError",
    "LedgerNamespace",
    "OrdersNamespace",
    "ScheduleNamespace",
    "SubmissionsNamespace",
    "VesselsNamespace",
    "connect",
]
