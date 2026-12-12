from __future__ import annotations

import json
from threading import Barrier, Lock
from urllib.error import URLError

import pytest

from organon.throughput import benchmark_throughput


class FakeResponse:
    def __init__(self, payload: dict[str, object], status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_benchmark_fires_simultaneously_and_writes_atomic_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    simultaneous_calls = Barrier(4)
    captured: list[tuple[str, dict[str, object], float]] = []
    captured_lock = Lock()

    def fake_urlopen(request, timeout: float) -> FakeResponse:
        payload = json.loads(request.data)
        with captured_lock:
            captured.append((request.full_url, payload, timeout))
        simultaneous_calls.wait(timeout=2)
        return FakeResponse(
            {"usage": {"prompt_tokens": 10, "completion_tokens": 20}}
        )

    monkeypatch.setattr("organon.throughput.urlopen", fake_urlopen)
    output = tmp_path / "throughput.json"
    report = benchmark_throughput(
        "test-model",
        base_url="http://127.0.0.1:1234/v1/",
        concurrency_levels=(4,),
        max_tokens=32,
        repeats=1,
        timeout=2,
        output_path=output,
        sampling={"temperature": .6, "top_p": .95, "top_k": 20},
    )

    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert not list(tmp_path.glob(".throughput.json.*.tmp"))
    run = report["runs"][0]
    assert run["successes"] == 4
    assert run["errors"] == 0
    assert run["prompt_tokens"] == 40
    assert run["completion_tokens"] == 80
    assert run["wall_time_seconds"] > 0
    assert run["aggregate_completion_tokens_per_second"] > 0
    assert len(run["requests"]) == 4
    assert all(request["latency_seconds"] >= 0 for request in run["requests"])
    assert all(url.endswith("/v1/chat/completions") for url, _, _ in captured)
    assert all(payload["model"] == "test-model" for _, payload, _ in captured)
    assert all(payload["max_tokens"] == 32 for _, payload, _ in captured)
    assert report["sampling"] == {"temperature": .6, "top_p": .95, "top_k": 20}
    assert all(report["sampling"].items() <= payload.items() for _, payload, _ in captured)
    assert all(timeout == 2 for _, _, timeout in captured)


def test_benchmark_records_request_errors_and_continues_repeats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0
    call_lock = Lock()

    def fake_urlopen(request, timeout: float) -> FakeResponse:
        nonlocal call_count
        with call_lock:
            call_count += 1
            current = call_count
        if current % 2 == 0:
            raise URLError("synthetic failure")
        return FakeResponse(
            {"usage": {"prompt_tokens": 7, "completion_tokens": 11}}
        )

    monkeypatch.setattr("organon.throughput.urlopen", fake_urlopen)
    report = benchmark_throughput(
        "test-model",
        concurrency_levels=(2,),
        max_tokens=16,
        repeats=2,
        timeout=1,
    )

    assert call_count == 4
    assert len(report["runs"]) == 2
    for run in report["runs"]:
        assert run["successes"] == 1
        assert run["errors"] == 1
        assert run["prompt_tokens"] == 7
        assert run["completion_tokens"] == 11
        assert sum(request["success"] for request in run["requests"]) == 1
        error = next(
            request["error"]
            for request in run["requests"]
            if not request["success"]
        )
        assert "URLError" in error
        assert "synthetic failure" in error


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model": ""}, "model"),
        ({"model": "m", "concurrency_levels": ()}, "concurrency_levels"),
        ({"model": "m", "concurrency_levels": (0,)}, "concurrency_levels"),
        ({"model": "m", "max_tokens": 0}, "max_tokens"),
        ({"model": "m", "repeats": 0}, "repeats"),
        ({"model": "m", "timeout": 0}, "timeout"),
    ],
)
def test_benchmark_validates_inputs(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        benchmark_throughput(**kwargs)
