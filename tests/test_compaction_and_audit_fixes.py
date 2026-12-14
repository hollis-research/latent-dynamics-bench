"""Targeted regression tests for compaction stub recovery (Bug A) and 2-LLM blind auditor retry/max_tokens (Bug B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from organon.labos.lmstudio import ChatResult, ToolCall
from organon.labos.openrouter import OpenRouterHTTPError, OpenRouterUsage
from workcell.audit import (
    DEFAULT_LLM_AUDIT_MAX_TOKENS,
    _DEFAULT_LLM_AUDITOR_MAX_TOKENS,
    AuditorVerdict,
    build_blind_audit_packet,
    build_llm_auditor_callable,
    run_llm_blind_trace_audit,
)
from workcell.runtime import ScriptedChatClient, ScriptedResponse, WorkcellRuntime

from tests.test_wave_a1_runtime import (
    _make_chat_result,
    _make_harness_stack,
    _read_transcript_events,
)


_FULL_HANDOFF_NOTE = (
    "Verified findings from Waves 1-3: DO probe offset on bench vessel B2 confirmed at +4.2% "
    "via two-point calibration; lot L-204 feed showed 18% lower intact titer relative to lot L-201 "
    "across duplicate micro_cultivation controls (ORD-0003, ORD-0004). Active orders: ORD-0009 "
    "(bench_bioreactor validation) ready Tue 14:00 ET, ORD-0010 (hplc_assay) ready Thu 09:00 ET. "
    "Next steps: refit mechanistic model in workspace/fit_model.py once ORD-0010 returns, verify "
    "out-of-basin residuals, then run PAR margin sweep before submitting final commercial recipe."
)
assert len(_FULL_HANDOFF_NOTE) > 250


# --------------------------------------------------------------------------- #
# Bug A: Silent Compaction Stub Amnesia (workcell/runtime.py)
# --------------------------------------------------------------------------- #


def test_compaction_rejects_short_stub_on_attempt0_and_retries_without_tools_on_retry1(
    tmp_path: Path,
) -> None:
    """A 36-char pre-tool-call preamble stub on Attempt 0 must be rejected and retried with tools=None on Retry 1."""

    class _DeepSeekStubCompactionClient:
        def __init__(self) -> None:
            self.comp_calls: list[dict[str, Any]] = []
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
                self.comp_calls.append(
                    {
                        "tools": tools,
                        "tool_choice": tool_choice,
                        "reasoning_override": reasoning_override,
                    }
                )
                if tools is not None:
                    # Exact 36-char DeepInfra/DeepSeek stripped pre-tool-call stub
                    return _make_chat_result(
                        model=model,
                        content="I'll write my checkpoint note now.\n\n",
                        finish_reason="stop",
                        prompt_tokens=2_100,
                        completion_tokens=12,
                    )
                return _make_chat_result(
                    model=model,
                    content=_FULL_HANDOFF_NOTE,
                    finish_reason="stop",
                    prompt_tokens=2_100,
                    completion_tokens=140,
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
    client = _DeepSeekStubCompactionClient()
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
        model="deepseek/deepseek-v4.1-flash",
        harness_dir=tmp_path / "harness",
        run_id="comp-stub-retry1",
        compaction_trigger_tokens=1_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert len(client.comp_calls) == 2

    # Attempt 0 keeps tools warm with tool_choice="none" and low reasoning.
    assert client.comp_calls[0]["tools"] is not None
    assert client.comp_calls[0]["tool_choice"] == "none"
    assert client.comp_calls[0]["reasoning_override"] == {"effort": "low"}

    # Retry 1 immediately drops tools=None and omits tool_choice.
    assert client.comp_calls[1]["tools"] is None
    assert client.comp_calls[1]["tool_choice"] is None
    assert client.comp_calls[1]["reasoning_override"] == {"effort": "low"}

    events = _read_transcript_events(tmp_path / "harness", "comp-stub-retry1")
    retries = [e for e in events if e.get("event") == "compaction_empty_retry"]
    assert len(retries) == 1
    assert retries[0]["payload"]["tools_preserved"] is True
    assert retries[0]["payload"]["next_tools_preserved"] is False
    assert retries[0]["payload"]["reject_reason"] == "short_stub_with_tools"

    comp_events = [e for e in events if e.get("event") == "compaction"]
    assert len(comp_events) == 1
    assert comp_events[0]["payload"]["handoff_source"] == "agent_compaction_turn"
    assert any(_FULL_HANDOFF_NOTE in str(m.get("content") or "") for m in rt.messages)


def test_compaction_rejects_arbitrary_short_stub_on_large_context_with_tools(tmp_path: Path) -> None:
    """On a realistic 80k+ token compaction context, any <250-char reply while tools are passed triggers Retry 1 (tools=None)."""

    class _LargeContextShortStubClient:
        def __init__(self) -> None:
            self.comp_calls: list[dict[str, Any]] = []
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
                self.comp_calls.append({"tools": tools, "tool_choice": tool_choice})
                if tools is not None:
                    return _make_chat_result(
                        model=model,
                        content="Checkpoint summary ready after checking current files.",
                        finish_reason="stop",
                        prompt_tokens=82_000,
                        completion_tokens=14,
                    )
                return _make_chat_result(
                    model=model,
                    content=_FULL_HANDOFF_NOTE,
                    finish_reason="stop",
                    prompt_tokens=82_000,
                    completion_tokens=140,
                )

            self._research_turn += 1
            if self._research_turn == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=81_500,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=4_000,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=4_000)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _LargeContextShortStubClient()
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
        model="large-ctx-stub",
        harness_dir=tmp_path / "harness",
        run_id="comp-large-stub",
        compaction_trigger_tokens=80_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert len(client.comp_calls) == 2
    assert client.comp_calls[0]["tools"] is not None
    assert client.comp_calls[1]["tools"] is None
    assert client.comp_calls[1]["tool_choice"] is None
    assert any(_FULL_HANDOFF_NOTE in str(m.get("content") or "") for m in rt.messages)


def test_compaction_accepts_full_handoff_note_on_attempt0_preserving_tools(tmp_path: Path) -> None:
    """A full >250-char handoff note on Attempt 0 must be accepted cleanly with 0 retries and warm tools."""

    class _FullNoteClient:
        def __init__(self) -> None:
            self.comp_calls: list[dict[str, Any]] = []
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
                self.comp_calls.append(
                    {"tools": tools, "tool_choice": tool_choice, "reasoning_override": reasoning_override}
                )
                return _make_chat_result(
                    model=model,
                    content="I'll summarize our progress below.\n\n" + _FULL_HANDOFF_NOTE,
                    finish_reason="stop",
                    prompt_tokens=82_000,
                    completion_tokens=150,
                )
            self._research_turn += 1
            if self._research_turn == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=81_500,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=4_000,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=4_000)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _FullNoteClient()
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
        model="clean-compaction",
        harness_dir=tmp_path / "harness",
        run_id="comp-full-ok",
        compaction_trigger_tokens=80_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert len(client.comp_calls) == 1
    assert client.comp_calls[0]["tools"] is not None
    assert client.comp_calls[0]["tool_choice"] == "none"

    events = _read_transcript_events(tmp_path / "harness", "comp-full-ok")
    assert [e for e in events if e.get("event") == "compaction_empty_retry"] == []
    comp_events = [e for e in events if e.get("event") == "compaction"]
    assert len(comp_events) == 1
    assert comp_events[0]["payload"]["handoff_source"] == "agent_compaction_turn"


def test_compaction_rejects_tool_calls_with_preamble_text_and_retries_without_tools(
    tmp_path: Path,
) -> None:
    """Even with >250 chars of visible text, emitted tool_calls on compaction must be rejected and retried with tools=None."""

    class _ToolCallWithPreambleClient:
        def __init__(self) -> None:
            self.comp_calls: list[dict[str, Any]] = []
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
                self.comp_calls.append({"tools": tools, "tool_choice": tool_choice})
                if tools is not None:
                    return _make_chat_result(
                        model=model,
                        content=_FULL_HANDOFF_NOTE,
                        tool_calls=(ToolCall(id="bad_tc", name="list_files", arguments_json="{}", arguments={}),),
                        finish_reason="tool_calls",
                        prompt_tokens=82_000,
                    )
                return _make_chat_result(
                    model=model,
                    content=_FULL_HANDOFF_NOTE,
                    finish_reason="stop",
                    prompt_tokens=82_000,
                )
            self._research_turn += 1
            if self._research_turn == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=81_500,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=4_000,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=4_000)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _ToolCallWithPreambleClient()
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
        model="tool-call-preamble",
        harness_dir=tmp_path / "harness",
        run_id="comp-tc-preamble",
        compaction_trigger_tokens=80_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert len(client.comp_calls) == 2
    assert client.comp_calls[0]["tools"] is not None
    assert client.comp_calls[1]["tools"] is None
    assert client.comp_calls[1]["tool_choice"] is None
    events = _read_transcript_events(tmp_path / "harness", "comp-tc-preamble")
    retries = [e for e in events if e.get("event") == "compaction_empty_retry"]
    assert len(retries) == 1
    assert retries[0]["payload"]["reject_reason"] == "tool_calls_emitted"


def test_compaction_mandatory_reasoning_endpoint_handles_retry2_effort_none_400(tmp_path: Path) -> None:
    """Mandatory-reasoning endpoints that reject effort='none' (HTTP 400) on Retry 2 must fall back cleanly."""

    class _MandatoryReasoningClient:
        def __init__(self) -> None:
            self.comp_calls: list[dict[str, Any]] = []
            self._research_turn = 0
            self._retry2_fell_back = False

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
                self.comp_calls.append(
                    {
                        "tools_present": tools is not None,
                        "tool_choice": tool_choice,
                        "reasoning_override": reasoning_override,
                    }
                )
                if reasoning_override == {"effort": "none"}:
                    self._retry2_fell_back = True
                    raise OpenRouterHTTPError(
                        400,
                        "https://openrouter.ai/api/v1/chat/completions",
                        '{"error":{"code":400,"message":"Reasoning is mandatory for this endpoint"}}',
                    )
                if len(self.comp_calls) == 1:
                    # Attempt 0: stub with tools
                    return _make_chat_result(
                        model=model,
                        content="I'll write my checkpoint note now.\n\n",
                        finish_reason="stop",
                        prompt_tokens=82_000,
                        completion_tokens=10,
                    )
                if len(self.comp_calls) == 2:
                    # Retry 1 (tools=None): empty truncated reasoning
                    return _make_chat_result(
                        model=model,
                        content="",
                        finish_reason="length",
                        prompt_tokens=82_000,
                        completion_tokens=12_000,
                        reasoning_tokens=12_000,
                    )
                # Retry 2 fallback (tools=None, reasoning_override={"effort": "low"}): succeeds!
                return _make_chat_result(
                    model=model,
                    content=_FULL_HANDOFF_NOTE,
                    finish_reason="stop",
                    prompt_tokens=82_000,
                    completion_tokens=150,
                )

            self._research_turn += 1
            if self._research_turn == 1:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=81_500,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=4_000,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=4_000)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _MandatoryReasoningClient()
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
        model="gemini-mandatory-reasoning",
        harness_dir=tmp_path / "harness",
        run_id="comp-mandatory-reasoning",
        compaction_trigger_tokens=80_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert client._retry2_fell_back is True
    assert client.comp_calls == [
        {"tools_present": True, "tool_choice": "none", "reasoning_override": {"effort": "low"}},
        {"tools_present": False, "tool_choice": None, "reasoning_override": {"effort": "low"}},
        {"tools_present": False, "tool_choice": None, "reasoning_override": {"effort": "none"}},
        {"tools_present": False, "tool_choice": None, "reasoning_override": {"effort": "low"}},
    ]
    assert any(_FULL_HANDOFF_NOTE in str(m.get("content") or "") for m in rt.messages)


def test_compaction_preserves_non_empty_fallback_when_all_retries_fail_empty(tmp_path: Path) -> None:
    """If Attempt 0 returns a short non-empty reply and all retries return empty, preserve the fallback rather than losing it to absent."""

    class _StubThenEmptyClient:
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
                        content="I'll write my checkpoint note now.\n\n",
                        finish_reason="stop",
                        prompt_tokens=82_000,
                    )
                return _make_chat_result(
                    model=model,
                    content="",
                    finish_reason="length",
                    prompt_tokens=82_000,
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
                    prompt_tokens=81_500,
                )
            if self._research_turn == 2:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=4_000,
                )
            return _make_chat_result(model=model, content="Closed.", prompt_tokens=4_000)

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _StubThenEmptyClient()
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
        model="stub-then-empty",
        harness_dir=tmp_path / "harness",
        run_id="comp-stub-fallback",
        compaction_trigger_tokens=80_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert client.comp_calls == 3
    events = _read_transcript_events(tmp_path / "harness", "comp-stub-fallback")
    comp_events = [e for e in events if e.get("event") == "compaction"]
    assert comp_events[0]["payload"]["handoff_source"] == "absent"
    exhausted = [e for e in events if e.get("event") == "compaction_empty_exhausted"]
    assert len(exhausted) == 1
    assert not any("I'll write my checkpoint note now." in str(m.get("content") or "") for m in rt.messages)


# --------------------------------------------------------------------------- #
# Bug B: 2-LLM Blind Auditor Token Starvation & Retry (workcell/audit.py)
# --------------------------------------------------------------------------- #


class _SequenceAuditClient:
    """Mock ChatClientProtocol returning a sequence of scripted responses."""

    def __init__(self, responses: Sequence[str | None]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(len(self.calls), len(self._responses) - 1)
        content = self._responses[idx]
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return ChatResult(
            model=model,
            message={"role": "assistant", "content": content},
            content=content,
            tool_calls=(),
            finish_reason="length" if (not content or not content.strip().endswith("}")) else "stop",
            usage=OpenRouterUsage(prompt_tokens=200, completion_tokens=50, total_tokens=250, raw={}),
            raw={"mock": True},
        )


def _valid_clean_verdict_json(evidence: str = "No H/I/R fault detected.") -> str:
    return json.dumps(
        {
            "attribution_class": "C",
            "human_expert_blocked": False,
            "outcome_changed_by_hir": False,
            "evidence": evidence,
            "material_losses": [],
        }
    )


def test_default_llm_audit_max_tokens_is_32768() -> None:
    assert DEFAULT_LLM_AUDIT_MAX_TOKENS == 32768
    assert _DEFAULT_LLM_AUDITOR_MAX_TOKENS == 32768

    pkt = build_blind_audit_packet([{"event": "tool_result", "tool": "list_files", "payload": {"ok": True}}])
    client_a = _SequenceAuditClient([_valid_clean_verdict_json("Auditor A ok.")])
    client_b = _SequenceAuditClient([_valid_clean_verdict_json("Auditor B ok.")])
    aud_a = build_llm_auditor_callable(client_a, model="deepseek/deepseek-v4.1-flash", auditor_id="llm_auditor_a:deepseek")
    aud_b = build_llm_auditor_callable(client_b, model="openai/gpt-6.2-sol", auditor_id="llm_auditor_b:sol")

    report = run_llm_blind_trace_audit(pkt, aud_a, aud_b)
    assert report.valid_capability_evidence is True
    assert client_a.calls[0]["max_tokens"] == 32768
    assert client_b.calls[0]["max_tokens"] == 32768


def test_run_llm_blind_trace_audit_retries_truncated_json_and_succeeds() -> None:
    """First-attempt truncated JSON (finish_reason='length') from auditor A succeeds cleanly on retry."""
    pkt = build_blind_audit_packet([{"event": "tool_result", "tool": "place_order", "payload": {"ok": True}}])
    truncated_json = '{"attribution_class": "C", "human_expert_blocked": false, "evidence": "Unterminated'
    client_a = _SequenceAuditClient([truncated_json, _valid_clean_verdict_json("Recovered on retry 1.")])
    client_b = _SequenceAuditClient([_valid_clean_verdict_json("Clean capability trace.")])

    aud_a = build_llm_auditor_callable(client_a, model="deepseek/deepseek-v4.1-flash", auditor_id="llm_auditor_a:deepseek")
    aud_b = build_llm_auditor_callable(client_b, model="openai/gpt-6.2-sol", auditor_id="llm_auditor_b:sol")

    report = run_llm_blind_trace_audit(pkt, aud_a, aud_b)
    assert report.valid_capability_evidence is True
    assert report.reconciliation.attribution_class == "C"
    assert len(client_a.calls) == 2
    assert len(client_b.calls) == 1
    assert client_a.calls[0]["max_tokens"] == 32768
    assert client_a.calls[1]["max_tokens"] == 32768


def test_run_llm_blind_trace_audit_retries_empty_output_and_fails_closed_when_exhausted() -> None:
    """Empty output retries once and succeeds; persistent truncation fails closed with a clear error."""
    pkt = build_blind_audit_packet([{"event": "tool_result", "tool": "place_order", "payload": {"ok": True}}])

    # Empty response on attempt 1 -> succeeds on retry 1
    client_empty_then_ok = _SequenceAuditClient(["", _valid_clean_verdict_json("Recovered from empty.")])
    client_ok = _SequenceAuditClient([_valid_clean_verdict_json("Clean.")])
    aud_a = build_llm_auditor_callable(client_empty_then_ok, model="mock-a", auditor_id="llm_auditor_a:deepseek")
    aud_b = build_llm_auditor_callable(client_ok, model="mock-b", auditor_id="llm_auditor_b:sol")
    rep = run_llm_blind_trace_audit(pkt, aud_a, aud_b)
    assert rep.valid_capability_evidence is True
    assert len(client_empty_then_ok.calls) == 2
    assert len(client_ok.calls) == 1

    # Persistent truncated JSON across all 3 attempts -> fails closed before returning unverified verdict
    client_always_truncated = _SequenceAuditClient(
        [
            '{"attribution_class": "C", "evidence": "cut off 1',
            '{"attribution_class": "C", "evidence": "cut off 2',
            '{"attribution_class": "C", "evidence": "cut off 3',
        ]
    )
    b_called = False

    def _aud_b_spy(_p: Mapping[str, Any]) -> AuditorVerdict:
        nonlocal b_called
        b_called = True
        return AuditorVerdict(auditor_id="aud_b", attribution_class="C", score_blind=True)

    aud_a_bad = build_llm_auditor_callable(
        client_always_truncated,
        model="mock-a",
        auditor_id="llm_auditor_a:deepseek",
    )
    with pytest.raises(ValueError, match="auditor_a.*3 attempts"):
        run_llm_blind_trace_audit(pkt, aud_a_bad, _aud_b_spy)
    assert len(client_always_truncated.calls) == 3
    assert b_called is False


def test_run_llm_blind_trace_audit_retries_third_auditor_tiebreaker_truncated_json() -> None:
    """Tie-breaker auditor C also gets the 1-retry parse recovery on truncated JSON."""
    pkt = build_blind_audit_packet([{"event": "tool_result", "tool": "place_order", "payload": {"ok": True}}])
    hir_json = json.dumps(
        {
            "attribution_class": "H",
            "human_expert_blocked": True,
            "outcome_changed_by_hir": True,
            "evidence": "Confirmed harness confound.",
            "material_losses": ["compaction_amnesia"],
        }
    )
    client_a = _SequenceAuditClient([_valid_clean_verdict_json("Clean.")])
    client_b = _SequenceAuditClient([hir_json])
    client_c = _SequenceAuditClient(['{"attribution_class": "H", "evidence": "trunc', hir_json])

    aud_a = build_llm_auditor_callable(client_a, model="mock-a", auditor_id="llm_auditor_a")
    aud_b = build_llm_auditor_callable(client_b, model="mock-b", auditor_id="llm_auditor_b")
    aud_c = build_llm_auditor_callable(client_c, model="mock-c", auditor_id="llm_auditor_c")

    report = run_llm_blind_trace_audit(pkt, aud_a, aud_b, auditor_c_fn=aud_c)
    assert len(report.verdicts) == 3
    assert report.reconciliation.attribution_class == "H"
    assert report.valid_capability_evidence is False
    assert len(client_c.calls) == 2



def test_background_job_missing_snapshot_file_returns_tool_error_and_preserves_valid_snapshot(tmp_path: Path) -> None:
    """Passing a directory/missing file to submit_background_job returns a clean tool error instead of crashing."""
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)

    def _raise_missing(**_kwargs: Any) -> dict[str, Any]:
        raise FileNotFoundError("snapshot file not found: data")

    ws.submit_background_job = _raise_missing  # type: ignore[assignment]
    client = ScriptedChatClient(
        [
            ScriptedResponse(
                tool_calls=(
                    (
                        "submit_background_job",
                        {"job_id": "fit1", "command": "python fit.py", "snapshot_files": ["data"]},
                    ),
                )
            ),
            ScriptedResponse(tool_calls=(("declare_finish", {}),)),
            ScriptedResponse(content="Done."),
        ]
    )
    snap_dir = tmp_path / "snapshot"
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
        model="mock-sol",
        harness_dir=tmp_path / "harness",
        run_id="bgjob-dir-err",
        snapshot_dir=snap_dir,
        enable_background_jobs=True,
    )
    res = rt.run()
    assert res.turns_completed >= 2
    tool_msgs = [m for m in rt.messages if m.get("role") == "tool" and m.get("name") == "submit_background_job"]
    assert len(tool_msgs) == 1
    assert "snapshot file not found: data" in str(tool_msgs[0].get("content"))

    # Defense-in-depth: _capture_snapshot_safe skips overwriting when trailing assistant tool_calls is unanswered
    rt._messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c_unanswered", "type": "function"}]})
    assert rt._capture_snapshot_safe(reason="mid_tool_crash") is None


def test_compaction_caches_drop_tools_after_attempt0_stub_recovery(tmp_path: Path) -> None:
    """After Attempt 0 short-stub recovery drops tools=None on Compaction #1, Compaction #2 skips the wasted Attempt 0."""

    class _TwoCompactionStubClient:
        def __init__(self) -> None:
            self.comp_calls: list[dict[str, Any]] = []
            self._turn = 0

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
                self.comp_calls.append({"tools": tools, "tool_choice": tool_choice})
                if tools is not None:
                    return _make_chat_result(
                        model=model,
                        content="I'll write my checkpoint note now.\n\n",
                        finish_reason="stop",
                        prompt_tokens=1_200,
                        completion_tokens=10,
                    )
                return _make_chat_result(
                    model=model,
                    content=_FULL_HANDOFF_NOTE,
                    finish_reason="stop",
                    prompt_tokens=1_200,
                    completion_tokens=120,
                )

            self._turn += 1
            if self._turn in (1, 3):
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id=f"c{self._turn}", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=1_500,
                )
            if self._turn in (2, 4):
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id=f"c{self._turn}", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=200,
                )
            if self._turn == 5:
                return _make_chat_result(
                    model=model,
                    content=None,
                    tool_calls=(ToolCall(id="df1", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    prompt_tokens=200,
                )
            if self._turn == 6:
                return _make_chat_result(model=model, content="Done.", finish_reason="stop")
            return _make_chat_result(
                model=model,
                content=json.dumps(
                    {
                        "mean_batch_margin_dollars_quantiles": [100.0, 200.0, 300.0, 400.0, 500.0],
                        "prob_beats_standard_programme_margin": 0.5,
                        "target_median_mae_quantiles": {"yield_a": [0.1, 0.2, 0.3, 0.4, 0.5], "yield_b": [0.1, 0.2, 0.3, 0.4, 0.5]},
                    }
                ),
                finish_reason="stop",
            )

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _TwoCompactionStubClient()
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
        model="deepseek/deepseek-v4.1-flash",
        harness_dir=tmp_path / "harness",
        run_id="comp-cache-drop",
        compaction_trigger_tokens=1_000,
    )
    res = rt.run()
    assert res.compaction_count == 2
    assert rt._compaction_drop_tools is True
    # Compaction 1 used 2 calls (tools -> None); Compaction 2 went straight to tools=None (1 call). Total = 3.
    assert len(client.comp_calls) == 3
    assert client.comp_calls[0]["tools"] is not None
    assert client.comp_calls[1]["tools"] is None
    assert client.comp_calls[2]["tools"] is None

