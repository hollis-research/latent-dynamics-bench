"""Out-of-process JSON-RPC boundary for the ORGANON simulator.

The boundary deliberately has no discovery, debug, reflection, or state-dump
method.  Every rejected request receives the same terse error text so private
implementation vocabulary cannot escape through exception messages.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
from typing import Any, Mapping

from .engine import SimulationUniverse


PUBLIC_METHODS = frozenset(
    {
        "configure_experiment",
        "run",
        "read_sensors",
        "build_instrument",
        "attach_instrument",
    }
)
_MAX_REQUEST_BYTES = 1_000_000


class SimulatorRPC:
    """Strict dispatcher around one trusted universe instance."""

    def __init__(self, universe: SimulationUniverse):
        self._universe = universe
        self._lock = threading.RLock()

    def dispatch(self, request: Any) -> dict[str, Any]:
        request_id: Any = None
        try:
            if not isinstance(request, Mapping):
                raise ValueError
            request_id = request.get("id")
            if set(request) - {"jsonrpc", "id", "method", "params"}:
                raise ValueError
            if request.get("jsonrpc") != "2.0" or request.get("method") not in PUBLIC_METHODS:
                raise ValueError
            params = request.get("params", {})
            if not isinstance(params, Mapping):
                raise ValueError
            # The HTTP server may receive concurrent agent calls.  Serialize
            # mutations of the deterministic universe while leaving the
            # boundary itself concurrent and responsive.
            with self._lock:
                result = self._invoke(str(request["method"]), params)
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32000, "message": "request rejected"},
            }

    def _invoke(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if method == "configure_experiment":
            if set(params) == {"config"} and isinstance(params["config"], Mapping):
                return self._universe.configure_experiment(params["config"])
            return self._universe.configure_experiment(params)
        if method == "run":
            self._require_keys(params, {"experiment_id"})
            return self._universe.run(params["experiment_id"])
        if method == "read_sensors":
            if set(params) - {"experiment_id", "start", "stop", "stride", "instrument_id"}:
                raise ValueError
            if "experiment_id" not in params:
                raise ValueError
            return self._universe.read_sensors(
                params["experiment_id"],
                start=params.get("start", 0),
                stop=params.get("stop"),
                stride=params.get("stride", 1),
                instrument_id=params.get("instrument_id"),
            )
        if method == "build_instrument":
            self._require_keys(params, {"components"})
            return self._universe.build_instrument(params["components"])
        if method == "attach_instrument":
            self._require_keys(params, {"experiment_id", "instrument_id"})
            return self._universe.attach_instrument(
                params["experiment_id"],
                params["instrument_id"],
            )
        raise ValueError

    @staticmethod
    def _require_keys(params: Mapping[str, Any], expected: set[str]) -> None:
        if set(params) != expected:
            raise ValueError


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], rpc: SimulatorRPC):
        super().__init__(address, handler)
        self.rpc = rpc


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler name
        try:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise ValueError
            length = int(raw_length)
            if not 0 < length <= _MAX_REQUEST_BYTES:
                raise ValueError
            raw = self.rfile.read(length)
            request = json.loads(raw)
            rpc = getattr(self.server, "rpc")
            response = rpc.dispatch(request)
            self._send(200, response)
        except Exception:
            self._send(
                400,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32000, "message": "request rejected"},
                },
            )

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler name
        self._send(404, {"error": "request rejected"})

    def _send(self, status: int, value: Mapping[str, Any]) -> None:
        payload = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


def make_server(
    host: str, port: int, seed: int, *, episode_stream_seed: int | None = None,
    identifier_key: bytes | None = None,
) -> ThreadingHTTPServer:
    """Construct a server; callers may use port zero for an ephemeral test port."""

    universe = SimulationUniverse(seed, episode_stream_seed=episode_stream_seed, identifier_key=identifier_key)
    return _Server((host, port), _Handler, SimulatorRPC(universe))


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    seed: int = 0,
    *,
    ready_fd: int | None = None,
    episode_stream_seed: int | None = None,
    identifier_key: bytes | None = None,
) -> None:
    server = make_server(host, port, seed, episode_stream_seed=episode_stream_seed, identifier_key=identifier_key)
    try:
        if ready_fd is not None:
            try:
                os.write(ready_fd, f"{server.server_address[1]}\n".encode("ascii"))
            finally:
                os.close(ready_fd)
        server.serve_forever(poll_interval=0.1)
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m organon.sim.rpc")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ready-fd", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--episode-stream-seed", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--identifier-key-fd", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    identifier_key = None
    if args.identifier_key_fd is not None:
        with os.fdopen(args.identifier_key_fd, "rb") as stream:
            identifier_key = stream.read(33)
    serve(
        args.host, args.port, args.seed, ready_fd=args.ready_fd,
        episode_stream_seed=args.episode_stream_seed, identifier_key=identifier_key,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
