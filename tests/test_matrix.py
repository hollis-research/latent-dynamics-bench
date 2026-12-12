from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from organon.config import load_config
from organon.matrix import _latency_efficient_concurrency, run_model_suite


class FakeScorecard:
    def __init__(self, campaign_id: str, status: str = "completed") -> None:
        self.campaign_id = campaign_id
        self.status = status
        self.abort_reason = None if status == "completed" else "synthetic abort"

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "status": self.status,
            "abort_reason": self.abort_reason,
            "checkpoints": [
                {
                    "budget_fraction": 0.25,
                    "rfs": 0.1,
                    "normalized_mse": 0.9,
                }
            ],
        }


class FakeRuntime:
    def __init__(
        self,
        events: list[tuple[Any, ...]],
        *,
        fail_load: set[str] | None = None,
        actual_parallel: dict[str, int] | None = None,
        recoverable: dict[str, str] | None = None,
    ) -> None:
        self.events = events
        self.fail_load = fail_load or set()
        self.actual_parallel = actual_parallel or {}
        self.recoverable = recoverable or {}
        self.inventory = [
            {
                "type": "llm",
                "modelKey": "model-a",
                "displayName": "Model A",
                "sizeBytes": 10,
            },
            {
                "type": "embedding",
                "modelKey": "embed-a",
                "displayName": "Embed A",
                "sizeBytes": 4,
            },
            {
                "type": "vlm",
                "modelKey": "model-b",
                "displayName": "Model B",
                "sizeBytes": 20,
            },
        ]
        self.managed: set[str] = set()

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self.inventory]

    def sequential_chat_queue(
        self, *, models: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        assert models == self.inventory
        return [
            {
                "position": position,
                "model_key": item["modelKey"],
                "display_name": item["displayName"],
                "estimated_required_bytes": item["sizeBytes"],
                "fits_when_loaded_alone": True,
                "load_policy": "exclusive",
                "unload_before_next": True,
            }
            for position, item in enumerate(
                [model for model in models if model["type"] in {"llm", "vlm"}],
                start=1,
            )
        ]

    def load_model(
        self,
        model_key: str,
        *,
        identifier: str,
        context_length: int,
        parallel: int,
        ttl_seconds: int,
    ) -> dict[str, Any]:
        self.events.append(
            (
                "load",
                model_key,
                identifier,
                context_length,
                parallel,
                ttl_seconds,
            )
        )
        if model_key in self.fail_load:
            raise RuntimeError(f"cannot load {model_key}")
        assert not self.managed
        self.managed.add(identifier)
        actual_parallel = self.actual_parallel.get(model_key, parallel)
        return {
            "model_key": model_key,
            "identifier": identifier,
            "status": "idle",
            "context_length": context_length + 128,
            "parallel": actual_parallel,
            "ttl_seconds": ttl_seconds,
            "requested_context_length": context_length,
            "requested_parallel": parallel,
            "requested_ttl_seconds": ttl_seconds,
            "configuration_mismatches": {
                "context_length": {
                    "requested": context_length,
                    "actual": context_length + 128,
                }
            },
        }

    def unload_model(self, identifier: str) -> bool:
        self.events.append(("unload", identifier))
        assert identifier in self.managed
        self.managed.remove(identifier)
        return True

    def reconcile_managed_instance(
        self, identifier: str, expected_model_key: str
    ) -> bool:
        self.events.append(("reconcile", identifier, expected_model_key))
        actual_model_key = self.recoverable.pop(identifier, None)
        if actual_model_key is None:
            return False
        if actual_model_key != expected_model_key:
            raise RuntimeError("recovered identifier refers to the wrong model")
        return True


def test_latency_efficient_concurrency_preserves_per_stream_speed() -> None:
    runs = [
        {
            "concurrency": 1,
            "successes": 1,
            "errors": 0,
            "aggregate_completion_tokens_per_second": 40.0,
        },
        {
            "concurrency": 2,
            "successes": 2,
            "errors": 0,
            "aggregate_completion_tokens_per_second": 64.0,
        },
        {
            "concurrency": 3,
            "successes": 3,
            "errors": 0,
            "aggregate_completion_tokens_per_second": 75.0,
        },
    ]

    assert _latency_efficient_concurrency(runs) == 2
    assert _latency_efficient_concurrency(
        [
            runs[0],
            {
                "concurrency": 2,
                "successes": 2,
                "errors": 0,
                "aggregate_completion_tokens_per_second": 48.0,
            },
        ]
    ) == 1

    with pytest.raises(ValueError, match="concurrency-1 baseline"):
        _latency_efficient_concurrency(runs[1:])


def _patch_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    events: list[tuple[Any, ...]],
    runtime: FakeRuntime,
    *,
    benchmark_failure: str | None = None,
) -> list[int]:
    baseline_seeds: list[int] = []

    def fake_baseline(
        output_root: Path,
        *,
        campaign_id: str,
        config: Any,
        universe_seed: int,
    ) -> Any:
        events.append(("baseline", universe_seed))
        baseline_seeds.append(universe_seed)
        return SimpleNamespace(
            artifacts=SimpleNamespace(
                scorecard=Path(output_root) / campaign_id / "scorecard.json"
            ),
            scorecard=FakeScorecard(campaign_id),
            ledger_verification=SimpleNamespace(valid=True),
            experiment_count=4,
            instrument_count=1,
        )

    def fake_benchmark(
        model: str,
        *,
        base_url: str,
        concurrency_levels: list[int],
        sampling: dict,
        max_tokens: int,
        repeats: int,
        timeout: float,
        output_path: str,
    ) -> dict[str, Any]:
        events.append(
            (
                "benchmark",
                model,
                tuple(concurrency_levels),
                max_tokens,
                Path(output_path),
            )
        )
        if benchmark_failure is not None and benchmark_failure in model:
            raise RuntimeError("synthetic throughput failure")
        runs = [
            {
                "concurrency": concurrency,
                "repeat": 1,
                "successes": concurrency,
                "errors": 0,
                "wall_time_seconds": 1.0,
                "completion_tokens": concurrency * 10,
                "aggregate_completion_tokens_per_second": concurrency * 10.0,
            }
            for concurrency in concurrency_levels
        ]
        return {"runs": runs}

    def fake_campaign(
        output_root: Path,
        *,
        model: str,
        campaign_id: str,
        config: Any,
        universe_seed: int,
        client: Any,
        max_rounds: int | None,
        max_concurrent_requests: int,
        mode: str,
        baseline_checkpoints: Any,
    ) -> Any:
        events.append(
            (
                "campaign",
                model,
                universe_seed,
                max_rounds,
                client,
                max_concurrent_requests,
                mode,
            )
        )
        assert baseline_checkpoints[0]["budget_fraction"] == 0.25
        return SimpleNamespace(
            artifacts=SimpleNamespace(
                scorecard=Path(output_root) / campaign_id / "scorecard.json"
            ),
            scorecard=FakeScorecard(campaign_id),
            ledger_verification=SimpleNamespace(valid=True),
        )

    monkeypatch.setattr("organon.matrix.LMStudioRuntime", lambda: runtime)
    monkeypatch.setattr(
        "organon.matrix.run_random_experimenter_baseline", fake_baseline
    )
    monkeypatch.setattr("organon.matrix.benchmark_throughput", fake_benchmark)
    monkeypatch.setattr("organon.matrix.run_model_campaign", fake_campaign)
    monkeypatch.setattr(
        "organon.matrix.LMStudioClient",
        lambda **kwargs: {"client_config": kwargs, "root": str(tmp_path)},
    )
    return baseline_seeds


def test_suite_loads_before_requests_and_uses_exact_identifier_through_unload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[tuple[Any, ...]] = []
    runtime = FakeRuntime(
        events,
        actual_parallel={"model-a": 1, "model-b": 3},
    )
    baseline_seeds = _patch_harness(monkeypatch, tmp_path, events, runtime)

    result = run_model_suite(
        tmp_path,
        config=load_config(),
        universe_seed=77,
        model_keys=["model-b", "model-a"],
        parallel=4,
        context_length=8_192,
        ttl_seconds=900,
        max_rounds=2,
        throughput_tokens=24,
    )

    assert baseline_seeds == [77]
    assert [entry["model_key"] for entry in result.report["models"]] == [
        "model-b",
        "model-a",
    ]
    for entry in result.report["models"]:
        identifier = entry["identifier"]
        indexes = {
            name: next(
                index
                for index, event in enumerate(events)
                if event[0] == name and identifier in event
            )
            for name in ("load", "benchmark", "campaign", "unload")
        }
        assert indexes["load"] < indexes["benchmark"] < indexes["campaign"] < indexes["unload"]
        assert entry["load"]["telemetry"]["requested_parallel"] == 4
        assert entry["load"]["telemetry"]["context_length"] == 8_320

    benchmark_levels = {
        event[1]: event[2] for event in events if event[0] == "benchmark"
    }
    assert benchmark_levels[result.report["models"][0]["identifier"]] == (1, 2, 3)
    assert benchmark_levels[result.report["models"][1]["identifier"]] == (1,)
    campaign_limits = {
        event[1]: event[5] for event in events if event[0] == "campaign"
    }
    assert campaign_limits[result.report["models"][0]["identifier"]] == 3
    assert campaign_limits[result.report["models"][1]["identifier"]] == 1
    assert result.report["models"][0]["campaign"]["concurrency"] == {
        "loaded": 3,
        "selected": 3,
        "minimum_per_stream_ratio": 0.70,
    }
    assert result.failed == 0
    assert result.completed == 3
    assert result.report["plan"]["mode"] == "benchmark"
    assert result.report["plan"]["condition"] == "neutral-v16"
    assert len(result.report["plan"]["condition_digest"]) == 64
    assert runtime.managed == set()
    assert json.loads(result.report_path.read_text(encoding="utf-8")) == result.report
    assert not list(tmp_path.glob(".suite-report.json.*.tmp"))


def test_suite_unloads_after_phase_error_then_continues_next_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[tuple[Any, ...]] = []
    runtime = FakeRuntime(events)
    _patch_harness(
        monkeypatch,
        tmp_path,
        events,
        runtime,
        benchmark_failure="001-",
    )

    result = run_model_suite(
        tmp_path,
        config=load_config(),
        model_keys=["model-a", "model-b"],
        parallel=2,
        keep_going=True,
    )

    first, second = result.report["models"]
    assert first["status"] == "failed"
    assert first["throughput"]["status"] == "failed"
    assert second["status"] == "completed"
    first_unload = events.index(("unload", first["identifier"]))
    second_load = next(
        index
        for index, event in enumerate(events)
        if event[0] == "load" and event[1] == "model-b"
    )
    assert first_unload < second_load
    assert not any(
        event[0] == "campaign" and event[1] == first["identifier"]
        for event in events
    )
    assert result.failed == 1
    assert runtime.managed == set()


def test_suite_resumes_pending_queue_without_repeating_terminal_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first_events: list[tuple[Any, ...]] = []
    first_runtime = FakeRuntime(first_events, fail_load={"model-a"})
    baseline_seeds = _patch_harness(
        monkeypatch, tmp_path, first_events, first_runtime
    )
    config = load_config()

    first = run_model_suite(
        tmp_path,
        config=config,
        universe_seed=101,
        model_keys=["model-a", "model-b"],
        keep_going=False,
    )
    assert first.report["status"] == "aborted"
    assert [entry["status"] for entry in first.report["models"]] == [
        "failed",
        "pending",
    ]

    second_events: list[tuple[Any, ...]] = []
    second_runtime = FakeRuntime(second_events)
    monkeypatch.setattr("organon.matrix.LMStudioRuntime", lambda: second_runtime)
    second = run_model_suite(
        tmp_path,
        config=config,
        universe_seed=101,
        model_keys=["model-a", "model-b"],
        keep_going=True,
    )

    assert baseline_seeds == [101]
    assert not any(
        event[0] == "load" and event[1] == "model-a" for event in second_events
    )
    assert any(
        event[0] == "load" and event[1] == "model-b" for event in second_events
    )
    assert [entry["status"] for entry in second.report["models"]] == [
        "failed",
        "completed",
    ]
    assert second.report["status"] == "completed"
    assert second.failed == 1


def test_suite_rejects_non_chat_selection_before_any_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[tuple[Any, ...]] = []
    runtime = FakeRuntime(events)
    monkeypatch.setattr("organon.matrix.LMStudioRuntime", lambda: runtime)

    with pytest.raises(ValueError, match="not chat-capable"):
        run_model_suite(
            tmp_path,
            config=load_config(),
            model_keys=["embed-a"],
        )

    assert events == []


def test_suite_interrupt_marks_phase_failed_and_unloads_exact_instance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[tuple[Any, ...]] = []
    runtime = FakeRuntime(events)
    _patch_harness(monkeypatch, tmp_path, events, runtime)

    def interrupt_benchmark(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr("organon.matrix.benchmark_throughput", interrupt_benchmark)
    with pytest.raises(KeyboardInterrupt):
        run_model_suite(
            tmp_path,
            config=load_config(),
            model_keys=["model-a"],
        )

    report = json.loads((tmp_path / "suite-report.json").read_text())
    entry = report["models"][0]
    assert report["status"] == "aborted"
    assert entry["status"] == "failed"
    assert entry["throughput"]["status"] == "failed"
    assert entry["unload"]["status"] == "completed"
    assert runtime.managed == set()


def test_suite_resume_reconciles_interrupted_exact_instance_before_next_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first_events: list[tuple[Any, ...]] = []
    first_runtime = FakeRuntime(first_events, fail_load={"model-a"})
    _patch_harness(monkeypatch, tmp_path, first_events, first_runtime)
    config = load_config()
    first = run_model_suite(
        tmp_path,
        config=config,
        model_keys=["model-a", "model-b"],
        keep_going=False,
    )
    report = dict(first.report)
    first_entry = report["models"][0]
    first_entry["status"] = "running"
    first_entry["phase"] = "campaign"
    first_entry["errors"] = []
    first_entry["unload"].update(
        {"status": "pending", "unloaded": None, "error": None}
    )
    first.report_path.write_text(json.dumps(report), encoding="utf-8")

    second_events: list[tuple[Any, ...]] = []
    interrupted_identifier = str(first_entry["identifier"])
    second_runtime = FakeRuntime(
        second_events,
        recoverable={interrupted_identifier: "model-a"},
    )
    monkeypatch.setattr("organon.matrix.LMStudioRuntime", lambda: second_runtime)
    resumed = run_model_suite(
        tmp_path,
        config=config,
        model_keys=["model-a", "model-b"],
        keep_going=True,
    )

    reconcile_index = second_events.index(
        ("reconcile", interrupted_identifier, "model-a")
    )
    next_load_index = next(
        index
        for index, event in enumerate(second_events)
        if event[0] == "load" and event[1] == "model-b"
    )
    assert reconcile_index < next_load_index
    assert resumed.report["models"][0]["status"] == "failed"
    assert resumed.report["models"][0]["unload"] == {
        "status": "completed",
        "identifier": interrupted_identifier,
        "unloaded": True,
        "error": None,
    }
    assert resumed.report["models"][1]["status"] == "completed"


def test_suite_lock_refuses_a_concurrent_process_before_inventory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def refuse_lock(*args: Any) -> None:
        raise BlockingIOError()

    monkeypatch.setattr("organon.matrix.fcntl.flock", refuse_lock)
    monkeypatch.setattr(
        "organon.matrix.LMStudioRuntime",
        lambda: pytest.fail("inventory must not run without the suite lock"),
    )

    with pytest.raises(RuntimeError, match="already running"):
        run_model_suite(tmp_path, config=load_config(), model_keys=["model-a"])
