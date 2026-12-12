"""Trusted client/context manager for the simulator process boundary."""

from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence
from urllib import error as url_error
from urllib import request as url_request

_LOOPBACK_OPENER = url_request.build_opener(url_request.ProxyHandler({}))


class SimulatorClientError(RuntimeError):
    """A neutral client failure that never repeats a server-side exception."""

    def __init__(self) -> None:
        super().__init__("request failed")


class SimulatorProcess:
    """Launch and call a fresh simulator behind JSON-RPC HTTP.

    Port zero is resolved by the child after it binds.  A private inherited pipe
    communicates the selected port, avoiding the usual choose-then-bind race.
    Readiness is then confirmed with a deliberately invalid JSON-RPC POST, so no
    public health or discovery route is added to the simulator.
    """

    def __init__(
        self,
        seed: int,
        *,
        episode_stream_seed: int | None = None,
        identifier_key: bytes | None = None,
        host: str = "127.0.0.1",
        startup_timeout: float = 10.0,
        request_timeout: float = 30.0,
        python: str | None = None,
        cwd: str | Path | None = None,
    ):
        self.seed = int(seed)
        self.episode_stream_seed = episode_stream_seed
        if identifier_key is not None and (type(identifier_key) is not bytes or len(identifier_key) != 32):
            raise ValueError("identifier key must contain 32 private bytes")
        self._identifier_key = identifier_key
        self.host = host
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.python = python or sys.executable
        self.cwd = None if cwd is None else str(cwd)
        self._process: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._next_id = 1
        self._id_lock = threading.Lock()

    @property
    def port(self) -> int:
        if self._port is None:
            raise SimulatorClientError()
        return self._port

    @property
    def endpoint(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def __enter__(self) -> "SimulatorProcess":
        if self._process is not None:
            raise SimulatorClientError()
        read_fd, write_fd = os.pipe()
        identifier_fd = None
        try:
            command = [
                self.python,
                "-m",
                "organon.sim.rpc",
                "--host",
                self.host,
                "--port",
                "0",
                "--seed",
                str(self.seed),
                "--ready-fd",
                str(write_fd),
            ]
            if self.episode_stream_seed is not None:
                command.extend(("--episode-stream-seed", str(self.episode_stream_seed)))
            child_fds = (write_fd,)
            if self._identifier_key is not None:
                identifier_fd, key_writer = os.pipe()
                with os.fdopen(key_writer, "wb") as stream:
                    stream.write(self._identifier_key)
                command.extend(("--identifier-key-fd", str(identifier_fd)))
                child_fds += (identifier_fd,)
            self._process = subprocess.Popen(
                command,
                cwd=self.cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                pass_fds=child_fds,
            )
        except Exception as exc:
            os.close(read_fd)
            os.close(write_fd)
            raise SimulatorClientError() from exc
        finally:
            if identifier_fd is not None:
                os.close(identifier_fd)
        os.close(write_fd)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(read_fd, selectors.EVENT_READ)
                events = selector.select(self.startup_timeout)
                if not events:
                    raise SimulatorClientError()
                payload = os.read(read_fd, 32)
                self._port = int(payload.strip())
        except Exception as exc:
            self.close()
            if isinstance(exc, SimulatorClientError):
                raise
            raise SimulatorClientError() from exc
        finally:
            os.close(read_fd)
        try:
            self._wait_until_responsive()
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        process = self._process
        self._process = None
        self._port = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3.0)

    def configure_experiment(self, config: Mapping[str, Any]) -> dict[str, Any]:
        return self.call("configure_experiment", {"config": dict(config)})

    def run(self, experiment_id: str) -> dict[str, Any]:
        return self.call("run", {"experiment_id": experiment_id})

    def read_sensors(
        self,
        experiment_id: str,
        *,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        instrument_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "experiment_id": experiment_id,
            "start": start,
            "stride": stride,
        }
        if stop is not None:
            params["stop"] = stop
        if instrument_id is not None:
            params["instrument_id"] = instrument_id
        return self.call("read_sensors", params)

    def build_instrument(self, components: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return self.call("build_instrument", {"components": list(components)})

    def attach_instrument(self, experiment_id: str, instrument_id: str) -> dict[str, Any]:
        return self.call(
            "attach_instrument",
            {"experiment_id": experiment_id, "instrument_id": instrument_id},
        )

    def call(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if self._process is None or self._process.poll() is not None:
            raise SimulatorClientError()
        with self._id_lock:
            request_id = self._next_id
            self._next_id += 1
        response = self._post(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": dict(params)},
            timeout=self.request_timeout,
        )
        if response.get("id") != request_id or "result" not in response:
            raise SimulatorClientError()
        result = response["result"]
        if not isinstance(result, dict):
            raise SimulatorClientError()
        return result

    def _wait_until_responsive(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while True:
            if self._process is None or self._process.poll() is not None:
                raise SimulatorClientError()
            try:
                response = self._post(
                    {"jsonrpc": "2.0", "id": 0, "method": "ready", "params": {}},
                    timeout=min(0.5, self.startup_timeout),
                )
                if isinstance(response.get("error"), dict):
                    return
            except SimulatorClientError:
                pass
            if time.monotonic() >= deadline:
                self.close()
                raise SimulatorClientError()
            time.sleep(0.02)

    def _post(self, payload: Mapping[str, Any], *, timeout: float) -> dict[str, Any]:
        try:
            body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
            request = url_request.Request(
                self.endpoint,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _LOOPBACK_OPENER.open(request, timeout=timeout) as response:
                value = json.loads(response.read())
            if not isinstance(value, dict):
                raise SimulatorClientError()
            return value
        except (OSError, ValueError, url_error.URLError, json.JSONDecodeError) as exc:
            raise SimulatorClientError() from exc
