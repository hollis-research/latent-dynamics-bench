from __future__ import annotations

import json
import math
import subprocess

import pytest

from organon.lmstudio_runtime import GIB, LMStudioRuntime


def completed(command: list[str], payload: object = None) -> subprocess.CompletedProcess[str]:
    stdout = "" if payload is None else json.dumps(payload)
    return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")


def test_lists_inventory_and_loaded_instances_as_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []
    responses = [
        [{"type": "llm", "modelKey": "model-a", "sizeBytes": 10}],
        [{"type": "llm", "modelKey": "model-a", "identifier": "run-a"}],
    ]

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        return completed(command, responses.pop(0))

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime(executable="/opt/lms")

    assert runtime.list_models()[0]["modelKey"] == "model-a"
    assert runtime.loaded_models()[0]["identifier"] == "run-a"
    assert [command for command, _ in calls] == [
        ["/opt/lms", "ls", "--json"],
        ["/opt/lms", "ps", "--json"],
    ]
    assert all(
        kwargs
        == {
            "check": True,
            "capture_output": True,
            "text": True,
            "timeout": 300.0,
        }
        for _, kwargs in calls
    )


def test_load_is_exclusive_noninteractive_and_unloads_only_managed_exact_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    ps_responses = [
        [],
        [
            {
                "type": "llm",
                "modelKey": "model-a",
                "identifier": "organon-run-a",
                "status": "idle",
                "contextLength": 80_896,
                "parallel": 3,
            }
        ],
        [
            {
                "type": "llm",
                "modelKey": "model-a",
                "identifier": "organon-run-a",
                "status": "idle",
                "contextLength": 80_896,
                "parallel": 3,
            }
        ],
    ]

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1:3] == ["ps", "--json"]:
            return completed(command, ps_responses.pop(0))
        return completed(command)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime()

    loaded = runtime.load_model(
        "model-a",
        identifier="organon-run-a",
        context_length=8192,
        parallel=4,
        ttl_seconds=900,
    )
    assert loaded["identifier"] == "organon-run-a"
    assert loaded["status"] == "idle"
    assert loaded["context_length"] == 80_896
    assert loaded["parallel"] == 3
    assert loaded["requested_context_length"] == 8192
    assert loaded["requested_parallel"] == 4
    assert loaded["requested_ttl_seconds"] == 900
    assert loaded["configuration_mismatches"] == {
        "context_length": {"requested": 8192, "actual": 80_896},
        "parallel": {"requested": 4, "actual": 3},
    }
    assert runtime.managed_instances == {"organon-run-a": "model-a"}
    assert calls[1] == [
        "lms",
        "load",
        "model-a",
        "--identifier",
        "organon-run-a",
        "--context-length",
        "8192",
        "--parallel",
        "4",
        "--ttl",
        "900",
        "--yes",
    ]

    calls_before_refusal = len(calls)
    with pytest.raises(PermissionError, match="unmanaged"):
        runtime.unload_model("somebody-elses-model")
    assert len(calls) == calls_before_refusal

    assert runtime.unload_model("organon-run-a") is True
    assert calls[-1] == ["lms", "unload", "organon-run-a"]
    assert runtime.managed_instances == {}


def test_load_polls_until_exact_instance_appears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ps_responses = [
        [],
        [],
        [
            {
                "type": "llm",
                "modelKey": "model-a",
                "identifier": "organon-run-a",
                "status": "generating",
                "contextLength": 4096,
                "parallel": 2,
            }
        ],
    ]

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[1:3] == ["ps", "--json"]:
            return completed(command, ps_responses.pop(0))
        return completed(command)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime(load_poll_interval_seconds=0)

    loaded = runtime.load_model(
        "model-a",
        identifier="organon-run-a",
        context_length=4096,
        parallel=2,
    )

    assert loaded["status"] == "generating"
    assert loaded["configuration_mismatches"] == {}


def test_load_fails_cleanly_when_exact_instance_never_appears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1:3] == ["ps", "--json"]:
            return completed(command, [])
        return completed(command)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime(
        load_poll_timeout_seconds=0,
        load_poll_interval_seconds=0,
    )

    with pytest.raises(RuntimeError, match="did not become ready"):
        runtime.load_model(
            "model-a",
            identifier="missing-instance",
            context_length=4096,
        )
    assert runtime.managed_instances == {}
    assert [command[1:3] for command in calls] == [
        ["ps", "--json"],
        ["load", "model-a"],
        ["ps", "--json"],
        ["ps", "--json"],
    ]


@pytest.mark.parametrize(
    ("instance", "message"),
    [
        (
            {
                "modelKey": "wrong-model",
                "identifier": "run-a",
                "status": "idle",
                "contextLength": 4096,
                "parallel": 4,
            },
            "resolved to model",
        ),
        (
            {
                "modelKey": "model-a",
                "identifier": "run-a",
                "status": "unloaded",
                "contextLength": 4096,
                "parallel": 4,
            },
            "status was 'unloaded'",
        ),
    ],
)
def test_load_verifies_exact_model_and_active_status(
    monkeypatch: pytest.MonkeyPatch,
    instance: dict[str, object],
    message: str,
) -> None:
    responses: list[list[dict[str, object]]] = [[], [instance], [instance]]
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1:3] == ["ps", "--json"]:
            return completed(command, responses.pop(0))
        return completed(command)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime(load_poll_timeout_seconds=0)

    with pytest.raises(RuntimeError, match=message):
        runtime.load_model(
            "model-a",
            identifier="run-a",
            context_length=4096,
        )
    assert runtime.managed_instances == {}
    assert calls[-1] == ["lms", "unload", "run-a"]


def test_load_interrupt_during_command_reconciles_and_unloads_exact_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    instance = {
        "modelKey": "model-a",
        "identifier": "run-a",
        "status": "idle",
        "contextLength": 4096,
        "parallel": 4,
    }
    ps_responses = [[], [instance], [instance]]

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1:3] == ["ps", "--json"]:
            return completed(command, ps_responses.pop(0))
        if command[1:3] == ["load", "model-a"]:
            raise KeyboardInterrupt()
        return completed(command)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime()

    with pytest.raises(KeyboardInterrupt):
        runtime.load_model(
            "model-a",
            identifier="run-a",
            context_length=4096,
        )

    assert calls[-1] == ["lms", "unload", "run-a"]
    assert runtime.managed_instances == {}


def test_load_interrupt_during_verification_unloads_fresh_exact_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    verification_poll_seen = False
    instance = {
        "modelKey": "model-a",
        "identifier": "run-a",
        "status": "idle",
        "contextLength": 4096,
        "parallel": 4,
    }

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal verification_poll_seen
        calls.append(command)
        if command[1:3] == ["ps", "--json"]:
            if len(calls) == 1:
                return completed(command, [])
            if not verification_poll_seen:
                verification_poll_seen = True
                raise KeyboardInterrupt()
            return completed(command, [instance])
        return completed(command)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime()

    with pytest.raises(KeyboardInterrupt):
        runtime.load_model(
            "model-a",
            identifier="run-a",
            context_length=4096,
        )

    assert calls[-1] == ["lms", "unload", "run-a"]
    assert runtime.managed_instances == {}


def test_reconcile_managed_instance_unloads_only_exact_matching_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    loaded = [
        {"modelKey": "unrelated", "identifier": "other-run"},
        {"modelKey": "model-a", "identifier": "run-a"},
    ]

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1:3] == ["ps", "--json"]:
            return completed(command, loaded)
        return completed(command)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime()

    assert runtime.reconcile_managed_instance("run-a", "model-a") is True
    assert calls[-1] == ["lms", "unload", "run-a"]
    assert [call for call in calls if call[1] == "unload"] == [
        ["lms", "unload", "run-a"]
    ]
    assert runtime.managed_instances == {}


def test_reconcile_managed_instance_returns_false_when_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return completed(command, [])

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime()

    assert runtime.reconcile_managed_instance("run-a", "model-a") is False
    assert calls == [["lms", "ps", "--json"]]
    assert runtime.managed_instances == {}


@pytest.mark.parametrize(
    ("loaded", "message"),
    [
        (
            [{"modelKey": "wrong-model", "identifier": "run-a"}],
            "refers to model",
        ),
        (
            [
                {"modelKey": "model-a", "identifier": "run-a"},
                {"modelKey": "model-a", "identifier": "run-a"},
            ],
            "duplicate identifier",
        ),
    ],
)
def test_reconcile_managed_instance_rejects_mismatch_or_duplicates(
    monkeypatch: pytest.MonkeyPatch,
    loaded: list[dict[str, object]],
    message: str,
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return completed(command, loaded)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime()

    with pytest.raises(RuntimeError, match=message):
        runtime.reconcile_managed_instance("run-a", "model-a")

    assert calls == [["lms", "ps", "--json"]]
    assert runtime.managed_instances == {}


def test_subprocess_timeout_is_bounded_and_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured.append((command, kwargs))
        raise subprocess.TimeoutExpired(command, timeout=1.25)

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime(command_timeout_seconds=1.25)

    with pytest.raises(RuntimeError, match="timed out after 1.25 seconds"):
        runtime.list_models()
    assert captured[0][1]["timeout"] == 1.25


def test_load_refuses_to_coload_with_an_existing_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return completed(
            command,
            [{"modelKey": "resident", "identifier": "resident-instance"}],
        )

    monkeypatch.setattr("organon.lmstudio_runtime.subprocess.run", fake_run)
    runtime = LMStudioRuntime()

    with pytest.raises(RuntimeError, match="exclusive scheduler load refused"):
        runtime.load_model(
            "candidate",
            identifier="candidate-run",
            context_length=4096,
        )
    assert calls == [["lms", "ps", "--json"]]


def test_fit_estimate_is_conservative_about_coloading() -> None:
    runtime = LMStudioRuntime(
        total_memory_bytes=48 * GIB,
        reserved_memory_bytes=8 * GIB,
        memory_multiplier=1.5,
    )
    inventory = [
        {"type": "llm", "modelKey": "resident", "sizeBytes": 10 * GIB},
        {"type": "llm", "modelKey": "candidate", "sizeBytes": 20 * GIB},
    ]

    alone = runtime.estimate_fit("candidate", models=inventory, loaded=())
    together = runtime.estimate_fit(
        "candidate",
        models=inventory,
        loaded=[{"modelKey": "resident", "sizeBytes": 10 * GIB}],
    )

    assert alone.fits is True
    assert alone.candidate_estimated_bytes == 30 * GIB
    assert together.fits is False
    assert together.loaded_estimated_bytes == 15 * GIB
    assert together.projected_estimated_bytes == 45 * GIB
    assert together.usable_memory_bytes == 40 * GIB


def test_unknown_loaded_size_fails_closed() -> None:
    runtime = LMStudioRuntime()
    inventory = [{"type": "llm", "modelKey": "candidate", "sizeBytes": GIB}]
    estimate = runtime.estimate_fit(
        "candidate",
        models=inventory,
        loaded=[{"modelKey": "unindexed-resident"}],
    )
    assert estimate.fits is False
    assert estimate.unknown_loaded_model_keys == ("unindexed-resident",)


def test_sequential_queue_contains_every_chat_model_but_not_embeddings() -> None:
    runtime = LMStudioRuntime()
    inventory = [
        {
            "type": "llm",
            "modelKey": "chat-a",
            "displayName": "Chat A",
            "sizeBytes": 2 * GIB,
        },
        {"type": "embedding", "modelKey": "embed", "sizeBytes": GIB},
        {"type": "vlm", "modelKey": "chat-b", "sizeBytes": 3 * GIB},
    ]

    queue = runtime.sequential_chat_queue(models=inventory)

    assert [item["model_key"] for item in queue] == ["chat-a", "chat-b"]
    assert [item["position"] for item in queue] == [1, 2]
    assert all(item["load_policy"] == "exclusive" for item in queue)
    assert all(item["unload_before_next"] is True for item in queue)
    assert all(item["fits_when_loaded_alone"] is True for item in queue)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_memory_bytes": 0},
        {"reserved_memory_bytes": -1},
        {"reserved_memory_bytes": 48 * GIB},
        {"memory_multiplier": 0.5},
        {"command_timeout_seconds": 0},
        {"command_timeout_seconds": math.inf},
        {"load_poll_timeout_seconds": -1},
        {"load_poll_interval_seconds": -1},
    ],
)
def test_runtime_validates_memory_policy(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LMStudioRuntime(**kwargs)
