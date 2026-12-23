"""Unit tests for Wave A1: Compaction, Adaptive Snapshotting, VM Heartbeats, and OpenRouter 402 Backoff."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
import sqlite3
import subprocess
import time
from typing import Any, Mapping, Sequence
import urllib.error
from unittest.mock import MagicMock

import pytest

from organon.labos.lmstudio import ChatResult, ToolCall
from organon.labos.openrouter import (
    PRE_GENERATION_TRANSIENT_402,
    TRANSIENT_402_BACKOFF_SECONDS,
    OpenRouterClient,
    OpenRouterHTTPError,
    OpenRouterSettings,
    OpenRouterStreamInterrupted,
    OpenRouterUsage,
)
from organon.labos.phase_spend import PhaseSpend, PhaseSpendError
from tests.workcell.test_runtime_and_snapshot import (
    _TestLabService,
    _TestLedger,
    _TestWorkstation,
    _make_harness_stack,
)
from workcell.runtime import (
    DEFAULT_SNAPSHOT_EVERY_N_TURNS,
    DefaultPredictorValidator,
    ScriptedChatClient,
    ScriptedResponse,
    StopReason,
    WorkcellRuntime,
)
from workcell.snapshot import ActionLogEntry, load_snapshot, save_snapshot
from workcell.types import COMPACTION_TRIGGER_TOKENS
from workcell.workstation.vm import QEMUWorkstationBackend


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _read_transcript_events(harness_dir: Path, run_id: str) -> list[dict[str, Any]]:
    path = harness_dir / "transcripts" / f"{run_id}.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_chat_result(
    *,
    model: str = "test-model",
    content: str | None = "ok",
    tool_calls: tuple[ToolCall, ...] = (),
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    reasoning_tokens: int = 0,
) -> ChatResult:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    return ChatResult(
        model=model,
        message=msg,
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=OpenRouterUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            reasoning_tokens=reasoning_tokens,
            raw={},
        ),
        raw={"choices": [{"finish_reason": finish_reason, "message": msg}]},
    )


# --------------------------------------------------------------------------- #
# 1. Compaction: low reasoning, warm tools prefix, empty retries, custom trigger
# --------------------------------------------------------------------------- #


def test_compaction_uses_low_reasoning_and_preserves_tools_for_prompt_cache(tmp_path: Path) -> None:
    class _SpyClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._step = 0

        def chat(
            self,
            *,
            model: str,
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]] | None = None,
            tool_choice: str | Mapping[str, Any] | None = None,
            max_tokens: int = 8192,
            temperature: float | None = None,
            extra: Mapping[str, Any] | None = None,
            reasoning_override: Mapping[str, Any] | None = None,
            require_usage: bool = True,
        ) -> ChatResult:
            self.calls.append(
                {
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "max_tokens": max_tokens,
                    "reasoning_override": reasoning_override,
                }
            )
            self._step += 1
            if self._step == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=2_000,
                )
            if self._step == 2:
                return _make_chat_result(
                    model=model,
                    content="Verified handoff note: lot A checked.",
                    finish_reason="stop",
                    prompt_tokens=2_100,
                )
            if self._step == 3:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=400,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=400)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _SpyClient()
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=client,
        model="spy-model",
        harness_dir=tmp_path / "harness",
        run_id="comp-low",
        compaction_trigger_tokens=1_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    research_call = client.calls[0]
    comp_call = client.calls[1]
    assert comp_call["reasoning_override"] == {"effort": "low"}
    assert comp_call["tool_choice"] == "none"
    assert comp_call["tools"] == research_call["tools"]
    assert comp_call["tools"] is not None and len(comp_call["tools"]) > 0

    events = _read_transcript_events(tmp_path / "harness", "comp-low")
    comp_events = [e for e in events if e.get("event") == "compaction"]
    assert len(comp_events) == 1
    assert comp_events[0]["payload"]["handoff_source"] == "agent_compaction_turn"


def test_compaction_falls_back_from_low_reasoning_on_http_400_preserving_tools(tmp_path: Path) -> None:
    class _RejectLowReasoningClient:
        def __init__(self) -> None:
            self.comp_calls: list[dict[str, Any]] = []
            self._step = 0

        def chat(
            self,
            *,
            model: str,
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]] | None = None,
            tool_choice: str | Mapping[str, Any] | None = None,
            max_tokens: int = 8192,
            temperature: float | None = None,
            extra: Mapping[str, Any] | None = None,
            reasoning_override: Mapping[str, Any] | None = None,
            require_usage: bool = True,
        ) -> ChatResult:
            self._step += 1
            if self._step == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=2_000,
                )
            if tool_choice == "none" or reasoning_override is not None:
                self.comp_calls.append(
                    {
                        "tools_present": tools is not None,
                        "tool_choice": tool_choice,
                        "reasoning_override": reasoning_override,
                    }
                )
                if reasoning_override == {"effort": "low"}:
                    raise OpenRouterHTTPError(
                        400,
                        "https://openrouter.ai/api/v1/chat/completions",
                        '{"error":{"code":400,"message":"Reasoning effort low is not supported on this endpoint"}}',
                    )
                return _make_chat_result(model=model, content="Fallback handoff succeeded.", prompt_tokens=2_100)
            if self._step == 4:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=400,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=400)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _RejectLowReasoningClient()
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=client,
        model="mandatory-high-reasoning",
        harness_dir=tmp_path / "harness",
        run_id="comp-fallback-reasoning",
        compaction_trigger_tokens=1_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert client.comp_calls == [
        {"tools_present": True, "tool_choice": "none", "reasoning_override": {"effort": "low"}},
        {"tools_present": True, "tool_choice": "none", "reasoning_override": None},
    ]


def test_compaction_tool_choice_none_rejected_keeps_tools_warm_before_stripping(tmp_path: Path) -> None:
    """Google AI Studio / Neon style rejection of tool_choice='none' must keep `tools` intact."""

    class _RejectToolChoiceNoneClient:
        def __init__(self) -> None:
            self.comp_attempts: list[dict[str, Any]] = []
            self._research_turn = 0
            self._in_compaction = False

        def chat(
            self,
            *,
            model: str,
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]] | None = None,
            tool_choice: str | Mapping[str, Any] | None = None,
            max_tokens: int = 8192,
            temperature: float | None = None,
            extra: Mapping[str, Any] | None = None,
            reasoning_override: Mapping[str, Any] | None = None,
            require_usage: bool = True,
        ) -> ChatResult:
            last_user = str(messages[-1].get("content") or "") if messages else ""
            if "Write the note you will read after your context checkpoint" in last_user:
                self.comp_attempts.append(
                    {
                        "tools_present": tools is not None and len(tools) > 0,
                        "tool_choice": tool_choice,
                        "reasoning_override": reasoning_override,
                    }
                )
                if tool_choice == "none":
                    raise OpenRouterHTTPError(
                        400,
                        "https://openrouter.ai/api/v1/chat/completions",
                        '{"error":{"code":400,"message":"tool_choice none is not supported by provider"}}',
                    )
                return _make_chat_result(model=model, content="Cache-warm handoff note.", prompt_tokens=2_100)

            self._research_turn += 1
            if self._research_turn == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=2_000,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=400,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=400)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _RejectToolChoiceNoneClient()
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=client,
        model="gemini-4-neon",
        harness_dir=tmp_path / "harness",
        run_id="comp-neon-cache",
        compaction_trigger_tokens=1_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert client.comp_attempts == [
        {"tools_present": True, "tool_choice": "none", "reasoning_override": {"effort": "low"}},
        {"tools_present": True, "tool_choice": None, "reasoning_override": {"effort": "low"}},
    ]


def test_compaction_retries_empty_handoff_and_succeeds_before_absent(tmp_path: Path) -> None:
    class _FlakyEmptyCompactionClient:
        def __init__(self) -> None:
            self.comp_calls = 0
            self._research_turn = 0

        def chat(
            self,
            *,
            model: str,
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]] | None = None,
            tool_choice: str | Mapping[str, Any] | None = None,
            max_tokens: int = 8192,
            temperature: float | None = None,
            extra: Mapping[str, Any] | None = None,
            reasoning_override: Mapping[str, Any] | None = None,
            require_usage: bool = True,
        ) -> ChatResult:
            last_user = str(messages[-1].get("content") or "") if messages else ""
            if "Write the note you will read after your context checkpoint" in last_user:
                self.comp_calls += 1
                if self.comp_calls == 1:
                    return _make_chat_result(
                        model=model,
                        content="",
                        finish_reason="length",
                        prompt_tokens=2_100,
                        completion_tokens=12_000,
                        reasoning_tokens=12_000,
                    )
                if self.comp_calls == 2:
                    return _make_chat_result(
                        model=model,
                        content="   \n\t  ",
                        finish_reason="stop",
                        prompt_tokens=2_100,
                        completion_tokens=4,
                    )
                return _make_chat_result(
                    model=model,
                    content="Recovered handoff summary on retry 2.",
                    finish_reason="stop",
                    prompt_tokens=2_100,
                    completion_tokens=30,
                )
            self._research_turn += 1
            if self._research_turn == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=2_000,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=400,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=400)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _FlakyEmptyCompactionClient()
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=client,
        model="fable-5.2",
        harness_dir=tmp_path / "harness",
        run_id="comp-retry-recover",
        compaction_trigger_tokens=1_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert client.comp_calls == 3

    events = _read_transcript_events(tmp_path / "harness", "comp-retry-recover")
    retries = [e for e in events if e.get("event") == "compaction_empty_retry"]
    comp_events = [e for e in events if e.get("event") == "compaction"]
    assert len(retries) == 2
    assert len(comp_events) == 1
    assert comp_events[0]["payload"]["handoff_source"] == "agent_compaction_turn"
    assert any(
        "Recovered handoff summary on retry 2." in str(m.get("content") or "")
        for m in rt.messages
    )


def test_compaction_marks_absent_only_after_retries_exhausted_and_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class _AlwaysEmptyCompactionClient:
        def __init__(self) -> None:
            self.comp_calls = 0
            self._research_turn = 0

        def chat(
            self,
            *,
            model: str,
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]] | None = None,
            tool_choice: str | Mapping[str, Any] | None = None,
            max_tokens: int = 8192,
            temperature: float | None = None,
            extra: Mapping[str, Any] | None = None,
            reasoning_override: Mapping[str, Any] | None = None,
            require_usage: bool = True,
        ) -> ChatResult:
            last_user = str(messages[-1].get("content") or "") if messages else ""
            if "Write the note you will read after your context checkpoint" in last_user:
                self.comp_calls += 1
                return _make_chat_result(
                    model=model,
                    content="",
                    finish_reason="length",
                    prompt_tokens=2_100,
                    completion_tokens=12_000,
                    reasoning_tokens=12_000,
                )
            self._research_turn += 1
            if self._research_turn == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=2_000,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=400,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=400)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _AlwaysEmptyCompactionClient()
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=client,
        model="always-empty",
        harness_dir=tmp_path / "harness",
        run_id="comp-exhausted",
        compaction_trigger_tokens=1_000,
    )
    with caplog.at_level(logging.WARNING, logger="workcell.runtime"):
        res = rt.run()

    assert res.compaction_count == 1
    assert client.comp_calls == 3  # initial + 2 retries
    assert any("remained empty after 2 retries" in rec.message for rec in caplog.records)

    events = _read_transcript_events(tmp_path / "harness", "comp-exhausted")
    assert len([e for e in events if e.get("event") == "compaction_empty_retry"]) == 2
    assert len([e for e in events if e.get("event") == "compaction_empty_exhausted"]) == 1
    comp_events = [e for e in events if e.get("event") == "compaction"]
    assert len(comp_events) == 1
    assert comp_events[0]["payload"]["handoff_source"] == "absent"


def test_compaction_trigger_tokens_default_128k_and_configurable_80k(tmp_path: Path) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    rt_default = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=None,
        model="default-trigger",
        harness_dir=tmp_path / "h_default",
    )
    assert rt_default.compaction_trigger_tokens == COMPACTION_TRIGGER_TOKENS == 128_000

    rt_80k = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=None,
        model="l4-trigger",
        harness_dir=tmp_path / "h_80k",
        compaction_trigger_tokens=80_000,
    )
    assert rt_80k.compaction_trigger_tokens == 80_000
    assert "80,000 tokens" in rt_80k.system_prompt


# --------------------------------------------------------------------------- #
# 2. Adaptive snapshotting (default 15, mandatory after compaction/end_shift/exit/exc)
# --------------------------------------------------------------------------- #


def test_adaptive_snapshotting_default_15_and_event_triggers(tmp_path: Path) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    # 16 turns:
    # - Turn 1 triggers high prompt tokens -> compaction right before turn 2 (post_compaction_1)
    # - Turn 3 calls end_shift -> post_end_shift_turn_3
    # - Turns 4..14: ordinary list_files -> NO periodic snapshots (default is 15!)
    # - Turn 15: periodic_turn_15
    # - Turn 16: declare_finish -> clean exit snapshots
    responses: list[ScriptedResponse] = [
        ScriptedResponse(tool_calls=(("list_files", {}),), prompt_tokens=2_000),  # turn 1 -> triggers compaction
        ScriptedResponse(content="Compaction note for turn 2.", prompt_tokens=2_100),  # compaction call
        ScriptedResponse(tool_calls=(("list_files", {}),), prompt_tokens=400),  # turn 2
        ScriptedResponse(tool_calls=(("end_shift", {}),), prompt_tokens=400),  # turn 3 -> post_end_shift
    ]
    for _ in range(4, 16):
        responses.append(ScriptedResponse(tool_calls=(("list_files", {}),), prompt_tokens=400))
    responses.append(ScriptedResponse(tool_calls=(("declare_finish", {}),), prompt_tokens=400))  # turn 16
    responses.append(ScriptedResponse(content="Final window closed.", prompt_tokens=400))
    responses.append(ScriptedResponse(content="{}", prompt_tokens=400))

    client = ScriptedChatClient(responses)
    snap_dir = tmp_path / "snap"
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=client,
        model="adaptive-snap",
        harness_dir=tmp_path / "harness",
        run_id="snap-test",
        compaction_trigger_tokens=1_000,
        snapshot_dir=snap_dir,
    )
    assert rt.snapshot_every_n_turns == DEFAULT_SNAPSHOT_EVERY_N_TURNS == 15

    recorded_reasons: list[str] = []
    orig_safe = rt._capture_snapshot_safe
    orig_capture = rt.capture_snapshot
    final_captures: list[int] = []

    def _spy_safe(*, reason: str) -> Path | None:
        recorded_reasons.append(reason)
        return orig_safe(reason=reason)

    def _spy_capture(dest_dir: Path | str) -> Path:
        final_captures.append(rt._turns_completed)
        return orig_capture(dest_dir)

    rt._capture_snapshot_safe = _spy_safe  # type: ignore[method-assign]
    rt.capture_snapshot = _spy_capture  # type: ignore[method-assign]

    res = rt.run()
    assert res.compaction_count == 1
    assert res.turns_completed == 16
    assert "post_compaction_1" in recorded_reasons
    assert "post_end_shift_turn_3" in recorded_reasons
    assert "periodic_turn_15" in recorded_reasons
    assert "periodic_turn_5" not in recorded_reasons
    assert "periodic_turn_10" not in recorded_reasons
    assert any(r.startswith("pre_final_window_") for r in recorded_reasons)
    # Final capture on clean exit also ran after final window
    assert final_captures[-1] == 16


def test_adaptive_snapshotting_captures_on_exception(tmp_path: Path) -> None:
    class _CrashOnTurn3Client:
        def __init__(self) -> None:
            self.n = 0

        def chat(self, **kwargs: Any) -> ChatResult:
            self.n += 1
            if self.n <= 2:
                return _make_chat_result(
                    content=None,
                    tool_calls=(ToolCall(id=f"c{self.n}", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=200,
                )
            raise OpenRouterStreamInterrupted("injected stream failure")

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    snap_dir = tmp_path / "snap_exc"
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=_CrashOnTurn3Client(),
        model="crash-model",
        harness_dir=tmp_path / "harness_exc",
        run_id="snap-exc",
        snapshot_dir=snap_dir,
    )
    reasons: list[str] = []
    orig_safe = rt._capture_snapshot_safe

    def _spy_safe(*, reason: str) -> Path | None:
        reasons.append(reason)
        return orig_safe(reason=reason)

    rt._capture_snapshot_safe = _spy_safe  # type: ignore[method-assign]
    with pytest.raises(OpenRouterStreamInterrupted):
        rt.run()
    assert "interrupted_recoverable" in reasons
    assert (snap_dir / "manifest.json").is_file()


# --------------------------------------------------------------------------- #
# 3. Background-job liveness heartbeats (vm.py + runtime.py)
# --------------------------------------------------------------------------- #


def test_vm_submit_background_job_emits_heartbeats_and_stops_cleanly(tmp_path: Path) -> None:
    import threading

    seen_three = threading.Event()
    ticks: list[float] = []

    def _on_tick() -> None:
        ticks.append(time.monotonic())
        if len(ticks) >= 3:
            seen_three.set()

    def _slow_runner(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_three.wait(timeout=2.0)
        return subprocess.CompletedProcess(args=list(cmd), returncode=0, stdout="done\n", stderr="")

    vm = QEMUWorkstationBackend(
        work_dir=tmp_path / "vm",
        dry_run_local=True,
        command_runner=_slow_runner,
    )
    vm.start(
        sim_now_iso="2031-05-01T09:00:00-04:00",
        boot_iso="2031-05-01T08:00:00-04:00",
        lab_order_filename="work_order.md",
        lab_order_text="Order text",
    )
    vm.write_file("job.py", "print('ok')\n")

    try:
        rec = vm.submit_background_job(
            job_id="JOB-HB-1",
            command="python3 job.py",
            snapshot_files=("job.py",),
            sim_now_iso="2031-05-01T09:00:00-04:00",
            heartbeat_callback=_on_tick,
            heartbeat_interval_seconds=0.02,
        )
        assert rec["status"] == "completed"
        count_after_return = len(ticks)
        assert count_after_return >= 3
        time.sleep(0.08)
        # Heartbeat thread must have terminated cleanly when the job finished.
        assert len(ticks) == count_after_return
    finally:
        vm.stop()


@pytest.mark.parametrize("use_vm_backend", [True, False])
def test_runtime_background_job_touches_live_state_during_long_compute(
    tmp_path: Path, use_vm_backend: bool
) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, _, metadata = _make_harness_stack(tmp_path)
    harness_dir = tmp_path / f"harness_{use_vm_backend}"
    live_path = harness_dir / "live_state.json"

    def _wait_for_live_state_update(baseline_mtime: int) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if live_path.is_file() and live_path.stat().st_mtime_ns > baseline_mtime:
                data = json.loads(live_path.read_text(encoding="utf-8"))
                if data.get("active_background_job_id") == "JOB-LONG":
                    return
            time.sleep(0.01)

    baseline_holder: list[int] = [0]

    if use_vm_backend:
        def _slow_runner(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            _wait_for_live_state_update(baseline_holder[0])
            return subprocess.CompletedProcess(args=list(cmd), returncode=0, stdout="ok", stderr="")

        ws: Any = QEMUWorkstationBackend(
            work_dir=tmp_path / "vm_rt",
            dry_run_local=True,
            command_runner=_slow_runner,
        )
    else:
        class _SlowMockWorkstation(_TestWorkstation):
            def submit_background_job(
                self,
                *,
                job_id: str,
                command: str,
                snapshot_files: Sequence[str],
                sim_now_iso: str,
            ) -> Mapping[str, Any]:
                _wait_for_live_state_update(baseline_holder[0])
                return super().submit_background_job(
                    job_id=job_id,
                    command=command,
                    snapshot_files=snapshot_files,
                    sim_now_iso=sim_now_iso,
                )

        ws = _SlowMockWorkstation(tmp_path / "ws_mock")

    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=None,
        model="bg-hb-model",
        harness_dir=harness_dir,
        run_id="bg-hb-run",
        background_job_heartbeat_seconds=0.02,
    )
    rt._initialize_fresh_run()
    ws.thaw()
    try:
        ws.write_file("fit.py", "print(1)\n")
        before_data = json.loads(live_path.read_text(encoding="utf-8"))
        before_mtime = live_path.stat().st_mtime_ns
        baseline_holder[0] = before_mtime

        reply, _ = rt._execute_background_job(
            {"command": "python3 fit.py", "snapshot_files": ["fit.py"], "job_id": "JOB-LONG"}
        )
        assert reply["ok"] is True
        after_data = json.loads(live_path.read_text(encoding="utf-8"))
        after_mtime = live_path.stat().st_mtime_ns
        assert after_mtime > before_mtime
        assert after_data["last_activity_wall_iso"] >= before_data["last_activity_wall_iso"]
        assert after_data["updated_wall_iso"] >= before_data["updated_wall_iso"]
        assert after_data.get("active_background_job_id") == "JOB-LONG"
    finally:
        ws.stop()


# --------------------------------------------------------------------------- #
# 4. OpenRouter HTTP 402 bounded exponential backoff (5s, 10s, 20s)
# --------------------------------------------------------------------------- #

_OR_MODEL = "google/gemini-4-neon"
_OR_PIN = "google-ai-studio/flex"
_OR_PROVIDER = "Google AI Studio"
_OR_USAGE = {
    "prompt_tokens": 23,
    "completion_tokens": 8,
    "total_tokens": 31,
    "completion_tokens_details": {"reasoning_tokens": 4},
    "cost": 0.0001,
}


def _make_phase_policy(tmp_path: Path, *, limit_usd: str = "0.050") -> Path:
    catalog = {
        "data": {
            "id": _OR_MODEL,
            "endpoints": [
                {
                    "tag": _OR_PIN,
                    "provider_name": _OR_PROVIDER,
                    "service_tier": "flex",
                    "context_length": 1000,
                    "pricing": {
                        "prompt": "0.000001",
                        "completion": "0.000002",
                        "internal_reasoning": "0.000002",
                    },
                }
            ],
        }
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "ledger": "phase.sqlite3",
                "limit_usd": limit_usd,
                "routes": {
                    _OR_MODEL: {
                        "pin": _OR_PIN,
                        "catalog": "catalog.json",
                        "service_tier": "flex",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return policy


def _sse_event(**data: Any) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\r\n\r\n"


def _sse_ok_response(text: str = "recovered") -> MagicMock:
    chunks = [
        _sse_event(
            id="gen-ok-402",
            model=_OR_MODEL,
            provider=_OR_PROVIDER,
            service_tier="flex",
            choices=[],
        ),
        _sse_event(choices=[{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]),
        _sse_event(usage=_OR_USAGE),
        b"data: [DONE]\n\n",
    ]
    resp = MagicMock()
    resp.headers = {"content-type": "text/event-stream; charset=utf-8"}
    resp.status = 200
    resp.__enter__.return_value = resp
    resp.read1.side_effect = chunks
    return resp


def _http_402(body: dict[str, Any], *, generation_id: str | None = None) -> urllib.error.HTTPError:
    headers: dict[str, str] = {}
    if generation_id is not None:
        headers["x-generation-id"] = generation_id
    return urllib.error.HTTPError(
        "http://offline",
        402,
        "Payment Required",
        headers,
        io.BytesIO(json.dumps(body).encode("utf-8")),
    )


def _stream_rows(client: OpenRouterClient) -> list[dict[str, Any]]:
    assert client.phase_spend is not None
    with sqlite3.connect(client.phase_spend.path) as db:
        db.row_factory = sqlite3.Row
        return [
            dict(r)
            for r in db.execute(
                """
                SELECT attempts.id, generation, attempts.status AS billing_status,
                       stream_attempts.status AS stream_status, receipt_usd, interruption
                FROM attempts JOIN stream_attempts ON attempts.id = stream_attempts.attempt
                ORDER BY attempts.id
                """
            )
        ]


def test_openrouter_402_in_flight_budget_exhausted_backs_off_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = _make_phase_policy(tmp_path)
    sleeps: list[float] = []
    client = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(policy),
            stream_liveness_seconds=5,
            retries=0,
        ),
        sleep=sleeps.append,
    )
    client._models = ()

    err_body = {"error": {"code": 402, "message": "in_flight_budget_exhausted: please retry"}}
    opener = MagicMock()
    opener.open.side_effect = [_http_402(err_body), _http_402(err_body), _sse_ok_response("ok-after-402")]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)

    res = client.chat(
        model=_OR_MODEL,
        max_tokens=128,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert res.content == "ok-after-402"
    assert sleeps == [5.0, 10.0]
    assert opener.open.call_count == 3
    assert client.cost.retries == 2
    assert client.phase_spend is not None
    assert client.phase_spend.report()["outstanding_usd"] == 0

    rows = _stream_rows(client)
    assert len(rows) == 3
    for row in rows[:2]:
        assert row["billing_status"] == "settled"
        assert row["receipt_usd"] == "0"
        assert row["interruption"] == PRE_GENERATION_TRANSIENT_402
    assert rows[2]["billing_status"] == "settled"
    assert rows[2]["stream_status"] == "completed"


def test_openrouter_402_null_provider_name_exhausts_backoff_and_raises_stream_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = _make_phase_policy(tmp_path)
    sleeps: list[float] = []
    client = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(policy),
            stream_liveness_seconds=5,
            retries=0,
        ),
        sleep=sleeps.append,
    )
    client._models = ()

    err_body = {
        "error": {
            "code": 402,
            "message": "Insufficient credits during auto-top-up",
            "metadata": {"provider_name": None},
        }
    }
    opener = MagicMock()
    opener.open.side_effect = [_http_402(err_body) for _ in range(4)]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)

    with pytest.raises(OpenRouterStreamInterrupted, match="transient HTTP 402"):
        client.chat(
            model=_OR_MODEL,
            max_tokens=128,
            messages=[{"role": "user", "content": "hi"}],
        )

    assert sleeps == list(TRANSIENT_402_BACKOFF_SECONDS) == [5.0, 10.0, 20.0]
    assert opener.open.call_count == 4
    assert client.phase_spend is not None
    assert client.phase_spend.report()["outstanding_usd"] == 0

    rows = _stream_rows(client)
    assert len(rows) == 4
    assert all(r["billing_status"] == "settled" and r["receipt_usd"] == "0" for r in rows)


def test_openrouter_402_preserves_phase_spend_invariants_for_ambiguous_plain_and_budget_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case 1: Ambiguous 402 with generation_id and no null provider_name -> unknown, no retry
    (tmp_path / "c1").mkdir(exist_ok=True)
    p1 = _make_phase_policy(tmp_path / "c1")
    sleeps1: list[float] = []
    c1 = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(p1),
            stream_liveness_seconds=5,
            retries=0,
        ),
        sleep=sleeps1.append,
    )
    c1._models = ()
    opener1 = MagicMock()
    opener1.open.side_effect = [
        _http_402({"error": {"code": 402, "message": "in_flight_budget_exhausted"}}, generation_id="gen-ambig")
    ]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener1)
    with pytest.raises(OpenRouterStreamInterrupted, match="billing review"):
        c1.chat(model=_OR_MODEL, max_tokens=128, messages=[{"role": "user", "content": "hi"}])
    assert sleeps1 == []
    assert opener1.open.call_count == 1
    assert c1.phase_spend is not None
    assert c1.phase_spend.report()["outstanding_usd"] > 0

    # Case 2: Plain 402 (no in_flight_budget_exhausted, no metadata.provider_name=null) -> immediate HTTPError
    (tmp_path / "c2").mkdir(exist_ok=True)
    p2 = _make_phase_policy(tmp_path / "c2")
    sleeps2: list[float] = []
    c2 = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(p2),
            stream_liveness_seconds=5,
            retries=0,
        ),
        sleep=sleeps2.append,
    )
    c2._models = ()
    opener2 = MagicMock()
    opener2.open.side_effect = [_http_402({"error": {"code": 402}})]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener2)
    with pytest.raises(OpenRouterHTTPError) as exc_info:
        c2.chat(model=_OR_MODEL, max_tokens=128, messages=[{"role": "user", "content": "hi"}])
    assert exc_info.value.status == 402
    assert sleeps2 == []
    assert opener2.open.call_count == 1
    assert c2.phase_spend is not None
    assert c2.phase_spend.report()["outstanding_usd"] == 0

    # Case 3: PhaseSpend limit is STILL strictly enforced before retrying a transient 402
    (tmp_path / "c3").mkdir(exist_ok=True)
    p3 = _make_phase_policy(tmp_path / "c3", limit_usd="0.002")
    peer = PhaseSpend(str(p3))

    def _consume_budget_during_sleep(seconds: float) -> None:
        # Another worker exhausts the remaining phase budget during backoff.
        peer.reserve(_OR_MODEL, 1_900_000)  # $0.0019 of $0.0020 limit

    c3 = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(p3),
            stream_liveness_seconds=5,
            retries=0,
        ),
        sleep=_consume_budget_during_sleep,
    )
    c3._models = ()
    opener3 = MagicMock()
    opener3.open.side_effect = [
        _http_402({"error": {"code": 402, "message": "in_flight_budget_exhausted"}}),
        _sse_ok_response("should-never-run"),
    ]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener3)
    with pytest.raises(PhaseSpendError):
        c3.chat(model=_OR_MODEL, max_tokens=128, messages=[{"role": "user", "content": "hi"}])
    # Second HTTP call was blocked by PhaseSpend.reserve, proving PhaseSpend limits are never bypassed.
    assert opener3.open.call_count == 1


# --------------------------------------------------------------------------- #
# 5. final_window HTTP 429 / PhaseSpend unknown recovery & snapshot hydration
# --------------------------------------------------------------------------- #


def test_openrouter_stream_unknown_attempt_sets_uncertain_receipt_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Case 1: HTTP 429 with generation ID marks phase.unknown and raises uncertain_receipt=True
    (tmp_path / "p429").mkdir()
    p429 = _make_phase_policy(tmp_path / "p429")
    c429 = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(p429),
            stream_liveness_seconds=5,
            stream_rate_limit_retries=2,
            retries=0,
        ),
        sleep=lambda _: None,
    )
    c429._models = ()
    err_429 = urllib.error.HTTPError(
        "http://offline",
        429,
        "Rate limit",
        {"x-generation-id": "gen-fw-429"},
        io.BytesIO(b'{"error":{"code":429,"message":"Rate limit"}}'),
    )
    opener_429 = MagicMock()
    opener_429.open.side_effect = [err_429]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener_429)

    with pytest.raises(OpenRouterStreamInterrupted, match="billing review") as exc_429:
        c429.chat(model=_OR_MODEL, max_tokens=128, messages=[{"role": "user", "content": "hi"}])
    assert exc_429.value.uncertain_receipt is True
    assert opener_429.open.call_count == 1
    rows_429 = _stream_rows(c429)
    assert len(rows_429) == 1
    assert rows_429[0]["billing_status"] == "unknown"
    assert rows_429[0]["generation"] == "gen-fw-429"

    # Case 2: Stream timeout before receipt marks phase.unknown and sets uncertain_receipt=True
    (tmp_path / "pnou").mkdir()
    p_nou = _make_phase_policy(tmp_path / "pnou")
    c_nou = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(p_nou),
            stream_liveness_seconds=5,
            retries=0,
        ),
        sleep=lambda _: None,
    )
    c_nou._models = ()
    resp_nou = MagicMock()
    resp_nou.headers = {"content-type": "text/event-stream; charset=utf-8"}
    resp_nou.status = 200
    resp_nou.__enter__.return_value = resp_nou
    resp_nou.read1.side_effect = [
        _sse_event(
            id="gen-no-usage",
            model=_OR_MODEL,
            provider=_OR_PROVIDER,
            service_tier="flex",
            choices=[],
        ),
        TimeoutError("socket stalled before usage"),
    ]
    opener_nou = MagicMock()
    opener_nou.open.side_effect = [resp_nou]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener_nou)

    with pytest.raises(OpenRouterStreamInterrupted, match="liveness timeout") as exc_nou:
        c_nou.chat(model=_OR_MODEL, max_tokens=128, messages=[{"role": "user", "content": "hi"}])
    assert exc_nou.value.uncertain_receipt is True
    rows_nou = _stream_rows(c_nou)
    assert len(rows_nou) == 1
    assert rows_nou[0]["billing_status"] == "unknown"


def test_final_window_does_not_swallow_recoverable_errors_and_resumes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pol").mkdir()
    policy = _make_phase_policy(tmp_path / "pol")
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path / "stack")
    harness_dir = tmp_path / "harness"
    snap_dir = tmp_path / "snap"
    targets = tuple(str(t) for t in plugin.prediction_targets)

    # Real OpenRouterClient backed by PhaseSpend for final_window HTTP 429 + unknown attempt:
    # 1) Research turn: declare_finish
    # 2) final_window turn 1: list_files (mid-window progress)
    # 3) final_window turn 2: HTTP 429 with generation header -> phase.unknown + uncertain_receipt=True
    def _tool_sse(call_id: str, name: str, args_json: str, *, gen: str) -> MagicMock:
        chunks = [
            _sse_event(
                id=gen,
                model=_OR_MODEL,
                provider=_OR_PROVIDER,
                service_tier="flex",
                choices=[],
            ),
            _sse_event(
                choices=[
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": args_json},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            ),
            _sse_event(usage=_OR_USAGE),
            b"data: [DONE]\n\n",
        ]
        resp = MagicMock()
        resp.headers = {"content-type": "text/event-stream; charset=utf-8"}
        resp.status = 200
        resp.__enter__.return_value = resp
        resp.read1.side_effect = chunks
        return resp

    err_429 = urllib.error.HTTPError(
        "http://offline",
        429,
        "Rate limit",
        {"x-generation-id": "gen-fw-mid-429"},
        io.BytesIO(b'{"error":{"code":429,"message":"Rate limit"}}'),
    )
    pred_code = (
        "def predict(condition):\n"
        "    return {\n"
        + "".join(f"        {t!r}: [0.4, 0.7, 1.0, 1.3, 1.6],\n" for t in targets)
        + "    }\n"
    )
    opener = MagicMock()
    opener.open.side_effect = [
        _tool_sse("call-write", "write_file", json.dumps({"path": "pred.py", "content": pred_code}), gen="gen-res-0"),
        _tool_sse("call-finish", "declare_finish", "{}", gen="gen-res-1"),
        _tool_sse("call-fw-read", "read_file", '{"path": "notepad/work_order.md"}', gen="gen-fw-1"),
        err_429,
    ]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener)

    or_client = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(policy),
            stream_liveness_seconds=5,
            stream_rate_limit_retries=2,
            retries=0,
        ),
        sleep=lambda _: None,
    )
    or_client._models = ()

    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=or_client,
        model=_OR_MODEL,
        harness_dir=harness_dir,
        run_id="fw-429-recover",
        max_output_tokens=128,
        snapshot_dir=snap_dir,
        predictor_validator=DefaultPredictorValidator(n_draws=4, determinism_checks=2),
    )

    # Must NOT be swallowed; must propagate OpenRouterStreamInterrupted immediately (no 2nd call into unresolved charge)
    with pytest.raises(OpenRouterStreamInterrupted, match="billing review") as fw_exc:
        rt.run()
    assert fw_exc.value.uncertain_receipt is True
    assert opener.open.call_count == 4

    live_state = json.loads((harness_dir / "live_state.json").read_text(encoding="utf-8"))
    assert live_state["status"] == "interrupted_recoverable"

    # Reconcile unknown attempt and verify snapshot did NOT falsely mark _final_window_completed=True
    assert or_client.phase_spend is not None
    rows = _stream_rows(or_client)
    unknown_rows = [r for r in rows if r["billing_status"] == "unknown"]
    assert len(unknown_rows) == 1
    or_client.phase_spend.settle(unknown_rows[0]["id"], "0", None)

    loaded = load_snapshot(
        snap_dir,
        workstation=ws,
        world_plugin=plugin,
        world=world,
        ledger_loader=lambda state, c: _TestLedger.from_snapshot(state, clock=c),
        lab_service_loader=lambda state, c, q, h, l: _TestLabService.from_snapshot(
            state,
            world_plugin=plugin,
            world=world,
            run_seed=int(metadata.run_seed),
            clock=c,
            event_queue=q,
            hook_registry=h,
            ledger=l,
        ),
    )
    assert loaded.snapshot.stop_reason == StopReason.DECLARED_FINISH.value
    assert loaded.snapshot.final_window_completed is False

    # Also test partial mid-final-window snapshot (if receipts/action_log ever recorded partial final_window activity)
    partial_snap_dir = tmp_path / "partial_fw_snap"
    save_snapshot(
        partial_snap_dir,
        metadata=loaded.snapshot.metadata,
        clock=loaded.clock,
        event_queue=loaded.event_queue,
        hook_registry=loaded.hook_registry,
        ledger=loaded.ledger,
        lab_service=loaded.lab_service,
        workstation=ws,
        messages=loaded.snapshot.messages,
        action_log=[
            *loaded.snapshot.action_log,
            ActionLogEntry(seq=999, turn_index=1, kind="final_window_tool", tool_name="list_files"),
        ],
        receipt_log=[*loaded.snapshot.receipt_log, {"kind": "final_window", "request_index": 1}],
        stop_reason=StopReason.DECLARED_FINISH.value,
        requests_used=loaded.snapshot.requests_used,
        turns_completed=loaded.snapshot.turns_completed,
        declared_finish=True,
        final_window_completed=False,
        self_forecast_completed=False,
    )
    loaded_partial = load_snapshot(
        partial_snap_dir,
        workstation=ws,
        world_plugin=plugin,
        world=world,
        ledger_loader=lambda state, c: _TestLedger.from_snapshot(state, clock=c),
        lab_service_loader=lambda state, c, q, h, l: _TestLabService.from_snapshot(
            state,
            world_plugin=plugin,
            world=world,
            run_seed=int(metadata.run_seed),
            clock=c,
            event_queue=q,
            hook_registry=h,
            ledger=l,
        ),
    )

    forecast_json = json.dumps(
        {
            "mean_batch_margin_dollars_quantiles": [100.0, 200.0, 300.0, 400.0, 500.0],
            "prob_beats_standard_programme_margin": 0.75,
            "target_median_mae_quantiles": {t: [0.1, 0.2, 0.3, 0.4, 0.5] for t in targets},
        }
    )
    resume_client = ScriptedChatClient(
        [
            ScriptedResponse(
                tool_calls=(
                    ("submit_decision", {"plan": {"x": 1.0, "u": 1.0}}),
                    ("submit_predictor", {"file_path": "pred.py"}),
                )
            ),
            ScriptedResponse(content=forecast_json),
        ]
    )
    rt_resumed = WorkcellRuntime.from_snapshot(
        loaded_partial,
        world_plugin=plugin,
        world=world,
        workstation=ws,
        client=resume_client,
        model=_OR_MODEL,
        harness_dir=harness_dir,
        run_id="fw-429-recover",
        snapshot_dir=snap_dir,
        predictor_validator=DefaultPredictorValidator(n_draws=4, determinism_checks=2),
    )
    assert rt_resumed._final_window_completed is False
    res = rt_resumed.run()
    assert res.stop_reason == StopReason.DECLARED_FINISH
    assert res.standing_decision == {"x": 1.0, "u": 1.0}
    assert res.standing_predictor is not None
    assert res.final_window_outcome is not None
    assert res.final_window_outcome.status == "accepted"
    assert res.self_forecast is not None


def test_self_forecast_propagates_recoverable_phase_spend_error(tmp_path: Path) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path / "sf")
    harness_dir = tmp_path / "harness_sf"
    snap_dir = tmp_path / "snap_sf"
    targets = tuple(str(t) for t in plugin.prediction_targets)
    pred_code = (
        "def predict(condition):\n"
        "    return {\n"
        + "".join(f"        {t!r}: [0.4, 0.7, 1.0, 1.3, 1.6],\n" for t in targets)
        + "    }\n"
    )

    class _FailSelfForecastClient:
        def __init__(self) -> None:
            self.step = 0
            self._inner = ScriptedChatClient(
                [
                    ScriptedResponse(
                        tool_calls=(
                            ("write_file", {"path": "pred.py", "content": pred_code}),
                            ("declare_finish", {}),
                        )
                    ),
                    ScriptedResponse(
                        tool_calls=(
                            ("submit_decision", {"plan": {"x": 1.0, "u": 1.0}}),
                            ("submit_predictor", {"file_path": "pred.py"}),
                        )
                    ),
                ]
            )

        def chat(self, **kwargs: Any) -> Any:
            self.step += 1
            if self.step <= 2:
                return self._inner.chat(**kwargs)
            raise PhaseSpendError("phase has an unresolved charge; reconcile before dispatch")

    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=_FailSelfForecastClient(),
        model="sf-recover-model",
        harness_dir=harness_dir,
        run_id="sf-429-recover",
        snapshot_dir=snap_dir,
        predictor_validator=DefaultPredictorValidator(n_draws=4, determinism_checks=2),
    )

    with pytest.raises(PhaseSpendError, match="unresolved charge"):
        rt.run()
    live_state = json.loads((harness_dir / "live_state.json").read_text(encoding="utf-8"))
    assert live_state["status"] == "interrupted_recoverable"
    loaded = load_snapshot(snap_dir, workstation=ws, world_plugin=plugin, world=world)
    assert loaded.snapshot.final_window_completed is False


def test_openrouter_routing_funnel_404_with_generation_id_settles_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenRouter 404 routing_funnel rejections never hit an upstream provider and must settle to $0."""
    import io
    import urllib.error

    def _http_404(body: dict[str, Any], *, generation_id: str) -> urllib.error.HTTPError:
        raw = json.dumps(body).encode("utf-8")
        hdrs = {"x-generation-id": generation_id}
        return urllib.error.HTTPError(
            "https://openrouter.ai/api/v1/chat/completions",
            404,
            "Not Found",
            hdrs,  # type: ignore[arg-type]
            io.BytesIO(raw),
        )

    # Case 1: routing_funnel 404 (no provider_name) settles to $0 immediately even with generation_id.
    (tmp_path / "r1").mkdir(exist_ok=True)
    p1 = _make_phase_policy(tmp_path / "r1")
    c1 = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(p1),
            stream_liveness_seconds=5,
            retries=0,
        ),
    )
    c1._models = ()
    routing_404 = {
        "error": {
            "code": 404,
            "message": "No endpoints found that support the provided 'tool_choice' value.",
            "metadata": {"routing_funnel": [{"step": "Initial Endpoints", "endpoint_count": 3}]},
        }
    }
    opener1 = MagicMock()
    opener1.open.side_effect = [_http_404(routing_404, generation_id="gen-route-404")]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener1)
    with pytest.raises(OpenRouterHTTPError) as exc_info:
        c1.chat(model=_OR_MODEL, max_tokens=128, messages=[{"role": "user", "content": "hi"}])
    assert exc_info.value.status == 404
    assert c1.phase_spend is not None
    assert c1.phase_spend.report()["outstanding_usd"] == 0

    # Case 2 (control): 404 with a non-null upstream provider_name + generation_id remains unknown.
    (tmp_path / "r2").mkdir(exist_ok=True)
    p2 = _make_phase_policy(tmp_path / "r2")
    c2 = OpenRouterClient(
        api_key="fixture",
        settings=OpenRouterSettings(
            provider_only=(_OR_PIN,),
            phase_spend_policy=str(p2),
            stream_liveness_seconds=5,
            retries=0,
        ),
    )
    c2._models = ()
    upstream_404 = {
        "error": {
            "code": 404,
            "message": "Upstream model not found",
            "metadata": {"provider_name": "Google AI Studio", "routing_funnel": []},
        }
    }
    opener2 = MagicMock()
    opener2.open.side_effect = [_http_404(upstream_404, generation_id="gen-upstream-404")]
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: opener2)
    with pytest.raises(OpenRouterStreamInterrupted, match="billing review"):
        c2.chat(model=_OR_MODEL, max_tokens=128, messages=[{"role": "user", "content": "hi"}])
    assert c2.phase_spend is not None
    assert c2.phase_spend.report()["outstanding_usd"] > 0
