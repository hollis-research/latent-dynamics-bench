"""Concurrent throughput measurements for OpenAI-compatible local models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from threading import Barrier, BrokenBarrierError
from time import perf_counter
from typing import Any, Iterable, Mapping
from urllib.request import Request, urlopen


_DEFAULT_MESSAGES = (
    {
        "role": "system",
        "content": (
            "You are a throughput test. Respond only with consecutive integers "
            "separated by spaces and continue until cut off."
        ),
    },
    {"role": "user", "content": "Start at 1."},
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _atomic_write_json(payload: dict[str, Any], path: Path | str) -> Path:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def _token_count(usage: Any, name: str) -> int:
    if not isinstance(usage, dict):
        raise ValueError("response is missing an object-valued usage field")
    value = usage.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"response usage.{name} must be a non-negative integer")
    return value


def _request_once(
    *,
    endpoint: str,
    body: bytes,
    timeout: float,
    request_index: int,
    ready: Barrier,
    group_start: dict[str, float],
) -> dict[str, Any]:
    try:
        ready.wait(timeout=max(timeout, 5.0))
    except BrokenBarrierError as exc:
        now = perf_counter()
        start = group_start.get("time", now)
        return {
            "request_index": request_index,
            "success": False,
            "latency_seconds": 0.0,
            "started_offset_seconds": round(now - start, 6),
            "finished_offset_seconds": round(now - start, 6),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "http_status": None,
            "error": f"{type(exc).__name__}: request start barrier failed",
        }

    started = perf_counter()
    status: int | None = None
    prompt_tokens = 0
    completion_tokens = 0
    error: str | None = None
    try:
        request = Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=timeout) as response:  # noqa: S310
            status = getattr(response, "status", None)
            raw_response = response.read()
        response_payload = json.loads(raw_response.decode("utf-8"))
        usage = response_payload.get("usage")
        prompt_tokens = _token_count(usage, "prompt_tokens")
        completion_tokens = _token_count(usage, "completion_tokens")
    except Exception as exc:  # A failed request is benchmark data, not a run abort.
        error = f"{type(exc).__name__}: {exc}"

    finished = perf_counter()
    start = group_start["time"]
    return {
        "request_index": request_index,
        "success": error is None,
        "latency_seconds": round(finished - started, 6),
        "started_offset_seconds": round(started - start, 6),
        "finished_offset_seconds": round(finished - start, 6),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "http_status": status,
        "error": error,
    }


def _run_group(
    *,
    endpoint: str,
    body: bytes,
    concurrency: int,
    repeat: int,
    timeout: float,
) -> dict[str, Any]:
    group_start: dict[str, float] = {}

    def release_workers() -> None:
        group_start["time"] = perf_counter()

    ready = Barrier(concurrency + 1, action=release_workers)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                _request_once,
                endpoint=endpoint,
                body=body,
                timeout=timeout,
                request_index=index,
                ready=ready,
                group_start=group_start,
            )
            for index in range(concurrency)
        ]
        try:
            ready.wait(timeout=max(timeout, 5.0))
        except BrokenBarrierError:
            group_start.setdefault("time", perf_counter())
        requests = [future.result() for future in futures]

    finished = perf_counter()
    wall_time = max(finished - group_start["time"], 0.0)
    successes = sum(request["success"] for request in requests)
    prompt_tokens = sum(request["prompt_tokens"] for request in requests)
    completion_tokens = sum(request["completion_tokens"] for request in requests)
    return {
        "concurrency": concurrency,
        "repeat": repeat,
        "successes": successes,
        "errors": concurrency - successes,
        "wall_time_seconds": round(wall_time, 6),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "aggregate_completion_tokens_per_second": round(
            completion_tokens / wall_time, 6
        )
        if wall_time > 0
        else 0.0,
        "requests": requests,
    }


def benchmark_throughput(
    model: str,
    base_url: str = "http://127.0.0.1:1234",
    concurrency_levels: Iterable[int] = (1, 2, 4),
    max_tokens: int = 96,
    repeats: int = 1,
    timeout: float = 180.0,
    output_path: Path | str | None = None,
    sampling: Mapping[str, float | int] | None = None,
) -> dict[str, Any]:
    """Benchmark simultaneous chat completions and optionally write atomic JSON.

    Each concurrency level is run ``repeats`` times. Workers wait at a barrier
    before sending their requests, so a level measures concurrent service rather
    than thread-pool submission order. Request failures are retained in the
    returned report and do not prevent later levels or repeats from running.
    """

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string")
    levels = tuple(concurrency_levels)
    if not levels:
        raise ValueError("concurrency_levels must not be empty")
    if any(
        isinstance(level, bool) or not isinstance(level, int) or level < 1
        for level in levels
    ):
        raise ValueError("concurrency_levels must contain positive integers")
    if len(set(levels)) != len(levels):
        raise ValueError("concurrency_levels must not contain duplicates")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive finite number")

    endpoint = _chat_completions_url(base_url.strip())
    decoder = dict(sampling) if sampling is not None else {"temperature": 0}
    request_payload = {
        **decoder,
        "model": model.strip(),
        "messages": list(_DEFAULT_MESSAGES),
        "max_tokens": max_tokens,
        "stream": False,
    }
    body = json.dumps(request_payload, separators=(",", ":")).encode("utf-8")
    started_at = _utc_now()
    runs = [
        _run_group(
            endpoint=endpoint,
            body=body,
            concurrency=level,
            repeat=repeat,
            timeout=float(timeout),
        )
        for level in levels
        for repeat in range(1, repeats + 1)
    ]
    report: dict[str, Any] = {
        "schema_version": "organon.throughput.v0",
        "model": model.strip(),
        "base_url": base_url.strip().rstrip("/"),
        "endpoint": endpoint,
        "sampling": decoder,
        "concurrency_levels": list(levels),
        "max_tokens": max_tokens,
        "repeats": repeats,
        "timeout_seconds": float(timeout),
        "started_at": started_at,
        "completed_at": _utc_now(),
        "runs": runs,
    }
    if output_path is not None:
        _atomic_write_json(report, output_path)
    return report


__all__ = ["benchmark_throughput"]
