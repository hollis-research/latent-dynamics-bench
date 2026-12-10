"""Regression tests for runtime, clock, containment, and prompt hardening."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from organon.containment import ContainmentError, GeneratorFingerprint
from organon.labos.lmstudio import ChatResult, ToolCall
from organon.labos.openrouter import OpenRouterUsage
from tests.workcell.stub_world import StubWorldPlugin
from tests.workcell.test_runtime_and_snapshot import (
    _TestLabService,
    _TestLedger,
    _TestWorkstation,
    _make_harness_stack,
)
from workcell.clock import FOREGROUND_GRACE_SECONDS, SimulatedClock
from workcell.events import EventQueue, HookRegistry
from workcell.lab_service import LabService
from workcell.ledger import ProjectLedger
from workcell.registry import list_registered_worlds, load_world
from workcell.runtime import (
    DEFAULT_NEUTRAL_HANDOFF_PROMPT,
    DEFAULT_HANDOFF_TOKEN_CAP,
    OPERATING_NOTES_RAW_TEMPLATE,
    DefaultPredictorValidator,
    ScriptedChatClient,
    ScriptedResponse,
    WorkcellRuntime,
    build_self_forecast_prompt,
    build_system_prompt,
    build_tool_schemas,
)
from workcell.snapshot import load_snapshot
from workcell.types import ConcurrencyConfig, RunMetadata, StopReason, WorkstationExecResult
from workcell.visible_registry import (
    ENGINE_VISIBLE_STRINGS,
    audit_all_model_visible_text,
    collect_engine_visible_strings,
)


def test_clock_15s_grace_and_remainder_accumulator_with_snapshot_restore() -> None:
    clock = SimulatedClock(
        start_iso="2031-05-01T09:00:00-05:00",
        deadline_iso="2031-05-10T17:00:00-05:00",
        hours_allocated=10.0,
    )
    assert FOREGROUND_GRACE_SECONDS == 15.0

    # <= 15s commands stay within grace: 0 min charged, remainder unchanged.
    assert clock.charge_foreground_compute(0.0) == 0
    assert clock.charge_foreground_compute(14.34) == 0
    assert clock.charge_foreground_compute(15.0) == 0
    assert clock.fg_remainder_seconds == pytest.approx(0.0)
    assert round(clock.hours_used * 60) == 0
    assert clock.raw_compute_seconds_log == (0.0, 14.34, 15.0)

    assert clock.charge_foreground_compute(61.0) == 1
    assert clock.fg_remainder_seconds == pytest.approx(1.0)
    assert round(clock.hours_used * 60) == 1

    clock2 = SimulatedClock(
        start_iso="2031-05-01T09:00:00-05:00",
        deadline_iso="2031-05-10T17:00:00-05:00",
        hours_allocated=10.0,
    )
    assert clock2.charge_foreground_compute(125.0) == 2
    assert clock2.fg_remainder_seconds == pytest.approx(5.0)

    # Sub-minute remainder carries cleanly across snapshot/restore.
    clock3 = SimulatedClock(
        start_iso="2031-05-01T09:00:00-05:00",
        deadline_iso="2031-05-10T17:00:00-05:00",
        hours_allocated=10.0,
    )
    assert clock3.charge_foreground_compute(40.0) == 0
    assert clock3.fg_remainder_seconds == pytest.approx(40.0)
    snap = clock3.snapshot_state()
    assert snap["fg_remainder_seconds"] == pytest.approx(40.0)

    restored = SimulatedClock.from_snapshot(snap)
    assert restored.fg_remainder_seconds == pytest.approx(40.0)
    assert restored.charge_foreground_compute(40.0) == 1
    assert restored.fg_remainder_seconds == pytest.approx(20.0)

    clock3.restore_state(restored.snapshot_state())
    assert clock3.fg_remainder_seconds == pytest.approx(20.0)
    assert clock3.charge_foreground_compute(40.0) == 1
    assert clock3.fg_remainder_seconds == pytest.approx(0.0)


@pytest.mark.parametrize(
    "exc_cls",
    [FileNotFoundError, PermissionError, ValueError, IsADirectoryError, OSError],
)
def test_all_five_file_tools_catch_os_and_path_exceptions(
    tmp_path: Path, exc_cls: type[Exception]
) -> None:
    class _FailingFilesWorkstation(_TestWorkstation):
        def read_file(self, path: str) -> str:
            raise exc_cls(f"read failed: {path}")

        def write_file(self, path: str, content: str, *, sim_ns: int | None = None) -> None:
            if path == "bad_write":
                raise exc_cls(f"write failed: {path}")
            super().write_file(path, content, sim_ns=sim_ns)

        def edit_file(self, path: str, target: str, replacement: str, *, sim_ns: int | None = None) -> None:
            raise exc_cls(f"edit failed: {path}")

        def delete_file(self, path: str) -> None:
            raise exc_cls(f"delete failed: {path}")

        def list_files(self, root: str = ".") -> tuple[str, ...]:
            raise exc_cls(f"list failed: {root}")

    plugin, world, clock, eq, hooks, ledger, lab, _, metadata = _make_harness_stack(tmp_path)
    ws = _FailingFilesWorkstation(tmp_path / "ws")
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
        model="scripted",
        harness_dir=tmp_path / "harness",
    )

    for tool_name, args in (
        ("read_file", {"path": "x.txt"}),
        ("write_file", {"path": "bad_write", "content": "hi"}),
        ("edit_file", {"path": "x.txt", "target": "a", "replacement": "b"}),
        ("delete_file", {"path": "x.txt"}),
        ("list_files", {"root": "."}),
    ):
        reply, _ = rt._execute_tool_call(tool_name, args)
        assert reply["ok"] is False
        assert "failed" in str(reply["error"]) or "not found" in str(reply["error"]).lower()


def test_final_window_parallel_dual_submission_executes_all_calls(tmp_path: Path) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    pred_code = (
        "def predict(condition):\n"
        "    return {\n"
        "        'yield_a': [0.4, 0.7, 1.0, 1.3, 1.6],\n"
        "        'yield_b': [0.2, 0.4, 0.6, 0.8, 1.0],\n"
        "    }\n"
    )
    ws.write_file("pred.py", pred_code)
    client = ScriptedChatClient(
        [
            ScriptedResponse(tool_calls=(("declare_finish", {}),)),
            ScriptedResponse(
                tool_calls=(
                    ("submit_decision", {"plan": {"x": 1.2, "u": 1.1}}),
                    ("submit_predictor", {"file_path": "pred.py"}),
                )
            ),
            ScriptedResponse(
                content=json.dumps(
                    {
                        "mean_batch_margin_dollars_quantiles": [100.0, 200.0, 300.0, 400.0, 500.0],
                        "prob_beats_standard_programme_margin": 0.75,
                        "target_median_mae_quantiles": {
                            "yield_a": [0.1, 0.2, 0.3, 0.4, 0.5],
                            "yield_b": [0.1, 0.2, 0.3, 0.4, 0.5],
                        },
                    }
                )
            ),
        ]
    )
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
        model="scripted-fw-parallel",
        harness_dir=tmp_path / "harness",
        predictor_validator=DefaultPredictorValidator(n_draws=6, determinism_checks=2),
    )
    res = rt.run()
    assert res.standing_decision == {"x": 1.2, "u": 1.1}
    assert res.standing_predictor is not None
    assert res.final_window_outcome is not None
    assert res.final_window_outcome.status == "accepted"
    assert res.final_window_outcome.accepted_submissions == 2
    assert res.final_window_outcome.tool_calls == 2
    assert res.final_window_outcome.requests == 1


def test_place_order_batch_charges_one_turn_fee_and_per_order_setup(tmp_path: Path) -> None:
    if "bioreactor" in list_registered_worlds():
        plugin = load_world("bioreactor")
        world = plugin.generate_world(1003, "L1")
        spec = plugin.tier_spec("L1")
        sop = dict(plugin.standard_recipe(world, "L1").payload)
        micro_recipe = {**sop, "o2_enrichment_pct": 21.0}
        orders_payload = [
            {"order_type": "micro_cultivation", "payload": {"recipe": micro_recipe}},
            {"order_type": "micro_cultivation", "payload": {"recipe": micro_recipe}},
            {"order_type": "do_calibration", "payload": {"vessel_kind": "micro"}},
            {"order_type": "hplc_assay", "payload": {"sample_id": "S-9999"}},  # fails
        ]
    else:
        class _BatchSetupStubPlugin(StubWorldPlugin):
            def tier_spec(self, tier_id: str) -> Mapping[str, Any]:
                spec = dict(super().tier_spec(tier_id))
                spec["deadline_iso"] = "2031-05-22T09:00:00-05:00"
                return spec

            def equipment_catalogue(self, tier_id: str) -> Mapping[str, Any]:
                return {
                    "micro_cultivation": {
                        "price_cents": 1_000,
                        "mode": "automated",
                        "minutes": 30,
                        "order_class": "experiment",
                    },
                    "do_calibration": {
                        "price_cents": 500,
                        "mode": "automated",
                        "minutes": 5,
                        "order_class": "calibration",
                    },
                    "hplc_assay": {
                        "price_cents": 500,
                        "mode": "automated",
                        "minutes": 5,
                        "order_class": "outcome_assay",
                    },
                }

            def validate_order(self, world, order, lab_state, sim_now_iso):
                if order.order_type == "micro_cultivation":
                    return True, None, 1_000, 30
                if order.order_type == "do_calibration":
                    return True, None, 500, 5
                return False, "unknown sample_id S-9999", 0, 0

            def simulate_order(self, world, order, noise_seed, lab_state, sim_now_iso, ready_at_iso):
                return True, {"ok": True, "ready_at": ready_at_iso}, None

        plugin = _BatchSetupStubPlugin()
        world = plugin.generate_world(1003, "L1")
        spec = plugin.tier_spec("L1")
        orders_payload = [
            {"order_type": "micro_cultivation", "payload": {"x": 1.0, "u": 1.0}},
            {"order_type": "micro_cultivation", "payload": {"x": 1.2, "u": 1.0}},
            {"order_type": "do_calibration", "payload": {"vessel_kind": "micro"}},
            {"order_type": "hplc_assay", "payload": {"sample_id": "S-9999"}},  # fails
        ]

    clock = SimulatedClock(
        start_iso=str(spec["start_iso"]),
        deadline_iso=str(spec["deadline_iso"]),
        timezone=plugin.site_timezone,
        hours_allocated=float(spec["hours_allocated"]),
    )
    svc = LabService(
        world_plugin=plugin,
        run_seed=1003,
        tier_id="L1",
        world=world,
        clock=clock,
        order_setup_minutes_cultivation=3,
        order_setup_minutes_assay=1,
        charge_order_setup_time=True,
    )
    ws = _TestWorkstation(tmp_path / "ws")
    metadata = RunMetadata(
        git_commit="test-commit",
        spec_sha256="spec-sha",
        lab_order_sha256="order-sha",
        tier_spec_sha256="tier-sha",
        model_profile={"model": "scripted"},
        concurrency=ConcurrencyConfig(),
        world_id=plugin.world_id,
        tier_id="L1",
        run_seed=1003,
    )
    client = ScriptedChatClient(
        [
            ScriptedResponse(
                tool_calls=(("place_order", {"orders": orders_payload}),)
            ),
            ScriptedResponse(tool_calls=(("declare_finish", {}),)),
            ScriptedResponse(content="Done."),
        ]
    )
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=svc.event_queue,
        hook_registry=svc.hook_registry,
        ledger=svc.ledger,
        lab_service=svc,
        workstation=ws,
        client=client,
        model="scripted-batch",
        harness_dir=tmp_path / "harness",
    )
    res = rt.run()
    assert round(res.hours_used * 60) == 17  # turn 1 (5) + setups (3+3+1+0) + turn 2 (5)
    tool_msgs = [m for m in res.messages if m.get("role") == "tool"]
    batch_reply = json.loads(tool_msgs[0]["content"].splitlines()[0])
    assert batch_reply["ok"] is False
    assert batch_reply["total_submitted"] == 4
    assert batch_reply["accepted_count"] == 3
    assert batch_reply["failed_count"] == 1
    assert len(batch_reply["orders"]) == 3
    assert len(batch_reply["results"]) == 4


def test_effective_call_ids_used_for_normal_and_incident_skipped_calls(tmp_path: Path) -> None:
    class _MissingIdClient:
        def __init__(self, responses: Sequence[tuple[ToolCall, ...]]) -> None:
            self._responses = list(responses)
            self._idx = 0

        def chat(self, *, model, messages, tools=None, tool_choice=None, max_tokens=None, **kwargs) -> ChatResult:
            tcs = self._responses[self._idx] if self._idx < len(self._responses) else ()
            self._idx += 1
            return ChatResult(
                model=model,
                message={"role": "assistant", "content": None if tcs else "Done."},
                content=None if tcs else "Done.",
                tool_calls=tcs,
                finish_reason="tool_calls" if tcs else "stop",
                usage=OpenRouterUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120, raw={}),
                raw={},
            )

    class _BoomExecWorkstation(_TestWorkstation):
        def exec(self, command: str, *, idle_timeout_seconds: float = 60.0) -> WorkstationExecResult:
            raise RuntimeError("virtio socket dead")

    plugin_ok, world_ok, clock_ok, eq_ok, hooks_ok, ledger_ok, lab_ok, ws_ok, meta_ok = _make_harness_stack(
        tmp_path / "ok"
    )
    client_ok = _MissingIdClient(
        [
            (
                ToolCall(id="", name="list_files", arguments_json="{}", arguments={}),
                ToolCall(id="", name="declare_finish", arguments_json="{}", arguments={}),
            ),
            (),
        ]
    )
    rt_ok = WorkcellRuntime(
        world_plugin=plugin_ok,
        world=world_ok,
        metadata=meta_ok,
        clock=clock_ok,
        event_queue=eq_ok,
        hook_registry=hooks_ok,
        ledger=ledger_ok,
        lab_service=lab_ok,
        workstation=ws_ok,
        client=client_ok,
        model="missing-id-ok",
        harness_dir=tmp_path / "h_ok",
    )
    res_ok = rt_ok.run()
    assert res_ok.stop_reason == StopReason.DECLARED_FINISH
    assert [m["tool_call_id"] for m in res_ok.messages if m.get("role") == "tool"] == ["call_1_0", "call_1_1"]

    plugin, world, clock, eq, hooks, ledger, lab, _, metadata = _make_harness_stack(tmp_path / "boom")
    client = _MissingIdClient(
        [
            (
                ToolCall(id="", name="shell_exec", arguments_json='{"command": "boom"}', arguments={"command": "boom"}),
                ToolCall(id="", name="list_files", arguments_json="{}", arguments={}),
                ToolCall(id="", name="ledger_statement", arguments_json="{}", arguments={}),
            ),
            (),
        ]
    )
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=_BoomExecWorkstation(tmp_path / "ws"),
        client=client,
        model="missing-id-boom",
        harness_dir=tmp_path / "harness",
    )
    res = rt.run()
    assert res.stop_reason == StopReason.INFRASTRUCTURE_INCIDENT
    tool_msgs = [m for m in res.messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1_0", "call_1_1", "call_1_2"]


def test_compaction_reasoning_override_and_12k_handoff_cap_and_prompt(tmp_path: Path) -> None:
    assert DEFAULT_HANDOFF_TOKEN_CAP == 12_000
    assert DEFAULT_NEUTRAL_HANDOFF_PROMPT.startswith(
        "Write the note you will read after your context checkpoint."
    )
    assert ENGINE_VISIBLE_STRINGS["handoff_prompt"] == DEFAULT_NEUTRAL_HANDOFF_PROMPT

    class _OverrideAwareClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._idx = 0

        def chat(
            self,
            *,
            model: str,
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]] | None = None,
            tool_choice: str | Mapping[str, Any] | None = None,
            max_tokens: int | None = None,
            extra: Mapping[str, Any] | None = None,
            reasoning_override: Mapping[str, Any] | None = None,
            require_usage: bool = True,
        ) -> ChatResult:
            self.calls.append(
                {
                    "max_tokens": max_tokens,
                    "tool_choice": tool_choice,
                    "extra": extra,
                    "reasoning_override": reasoning_override,
                }
            )
            self._idx += 1
            if self._idx == 1:
                return ChatResult(
                    model=model,
                    message={"role": "assistant", "content": None},
                    content=None,
                    tool_calls=(ToolCall(id="c1", name="list_files", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    usage=OpenRouterUsage(prompt_tokens=2_000, completion_tokens=20, total_tokens=2_020, raw={}),
                    raw={},
                )
            if self._idx == 2:
                return ChatResult(
                    model=model,
                    message={"role": "assistant", "content": "Handoff summary."},
                    content="Handoff summary.",
                    tool_calls=(),
                    finish_reason="stop",
                    usage=OpenRouterUsage(prompt_tokens=2_100, completion_tokens=10, total_tokens=2_110, raw={}),
                    raw={},
                )
            if self._idx == 3:
                return ChatResult(
                    model=model,
                    message={"role": "assistant", "content": None},
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="declare_finish", arguments_json="{}", arguments={}),),
                    finish_reason="tool_calls",
                    usage=OpenRouterUsage(prompt_tokens=500, completion_tokens=10, total_tokens=510, raw={}),
                    raw={},
                )
            return ChatResult(
                model=model,
                message={"role": "assistant", "content": "Closed."},
                content="Closed.",
                tool_calls=(),
                finish_reason="stop",
                usage=OpenRouterUsage(prompt_tokens=500, completion_tokens=10, total_tokens=510, raw={}),
                raw={},
            )

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    client = _OverrideAwareClient()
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
        model="override-aware",
        harness_dir=tmp_path / "harness",
        compaction_trigger_tokens=1_000,
    )
    res = rt.run()
    assert res.compaction_count == 1
    assert rt.handoff_token_cap == 12_000
    assert "a note of up to 12,000 tokens." in rt.system_prompt
    comp_call = client.calls[1]
    assert comp_call["tool_choice"] == "none"
    assert comp_call["max_tokens"] == 12_000
    assert comp_call["reasoning_override"] == {"effort": "low"}


def test_self_forecast_prompt_item2_aligned_with_lab_order() -> None:
    expected = (
        "beats the standard operating procedure on commercial campaign margin "
        "(excluding authorized laboratory development spend)."
    )
    sf_rt = build_self_forecast_prompt(("intact_titer_g_l", "final_dry_biomass_g_l"))
    assert "prob_beats_standard_programme_margin" in sf_rt
    assert expected in sf_rt
    assert expected in ENGINE_VISIBLE_STRINGS["self_forecast_prompt"]


def test_capture_ws_text_files_uses_host_stat_diff_when_workspace_dir_present(tmp_path: Path) -> None:
    class _LocalDirWorkstation(_TestWorkstation):
        def __init__(self, root_dir: Path) -> None:
            super().__init__(root_dir)
            self._workspace_dir = root_dir / "workspace"
            self._workspace_dir.mkdir(parents=True, exist_ok=True)
            self.read_calls = 0
            self.list_calls = 0

        def read_file(self, path: str) -> str:
            self.read_calls += 1
            return (self._workspace_dir / path).read_text(encoding="utf-8")

        def list_files(self, root: str = ".") -> tuple[str, ...]:
            self.list_calls += 1
            return tuple(
                sorted(
                    p.relative_to(self._workspace_dir).as_posix()
                    for p in self._workspace_dir.rglob("*")
                    if p.is_file()
                )
            )

    plugin, world, clock, eq, hooks, ledger, lab, _, metadata = _make_harness_stack(tmp_path)
    ws = _LocalDirWorkstation(tmp_path / "ws_local")
    (ws._workspace_dir / "a.txt").write_text("alpha", encoding="utf-8")
    (ws._workspace_dir / "b.txt").write_text("beta", encoding="utf-8")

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
        model="scripted",
        harness_dir=tmp_path / "harness",
    )

    snap1 = rt._capture_ws_text_files()
    assert snap1 == {"a.txt": "alpha", "b.txt": "beta"}
    assert ws.read_calls == 0
    assert ws.list_calls == 0

    (ws._workspace_dir / "a.txt").write_text("alpha-updated!", encoding="utf-8")
    (ws._workspace_dir / "b.txt").unlink()
    snap2 = rt._capture_ws_text_files()
    assert snap2 == {"a.txt": "alpha-updated!"}
    assert ws.read_calls == 0
    assert ws.list_calls == 0


def test_containment_write_guard_blocks_truth_and_tracks_harness_authored_paths(tmp_path: Path) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    secret_val = 1.3749281746251
    fp = GeneratorFingerprint(values={f"{secret_val:.11e}": "secret_k"}, keys=frozenset({"secret_k"}))

    lab.fingerprint = fp  # type: ignore[attr-defined]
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
        model="scripted",
        harness_dir=tmp_path / "harness",
    )
    rt._initialize_fresh_run()
    assert "notepad/work_order.md" in rt.harness_authored_paths

    truncated, rel = rt._truncate_and_spill("clean text\n" * 2000, prefix="exec")
    assert rel is not None and rel in rt.harness_authored_paths
    assert "clean text" in truncated

    with pytest.raises(ContainmentError):
        rt._truncate_and_spill(f"leaked={secret_val!r}\n" + ("x" * 13_000), prefix="exec")

    with pytest.raises(ContainmentError):
        rt._cap_tool_reply_dict(
            {"ok": True, "secret_k_true": 42.0, "pad": "x" * 13_000},
            prefix="order",
        )


def test_world_agnostic_operating_notes_and_visible_registry_audit() -> None:
    stub = StubWorldPlugin()
    stub_prompt = build_system_prompt(world_plugin=stub)
    assert "Meadowbrook Instruments" in stub_prompt
    assert "`meadowbrook` library" in stub_prompt
    assert "Meadowbrook Instruments site time, Central." in stub_prompt

    default_prompt = build_system_prompt()
    assert "Aldervale Biologics" in default_prompt
    assert "`aldervale` library" in default_prompt
    assert "Aldervale Biologics site time, Eastern." in default_prompt

    collected = collect_engine_visible_strings(tool_schemas=build_tool_schemas())
    assert "operating_notes_template" in collected
    assert collected["operating_notes_template"] == OPERATING_NOTES_RAW_TEMPLATE

    if "bioreactor" in list_registered_worlds():
        bio_plugin = load_world("bioreactor")
        bio_world = bio_plugin.generate_world(101, "L1")
        report = audit_all_model_visible_text(
            world_plugin=bio_plugin,
            world=bio_world,
            tier_id="L1",
            tool_schemas=build_tool_schemas(),
            client_source_path=Path("workcell/client.py"),
            extra_sources={
                "bio_prompt": build_system_prompt(
                    world_plugin=bio_plugin,
                    tier_spec=bio_plugin.tier_spec("L1"),
                ),
                "self_forecast_bio": build_self_forecast_prompt(bio_plugin.prediction_targets),
            },
        )
        assert report.passed, f"unexpected visible audit findings: {report.findings}"
        assert len(report.findings) == 0


def test_idempotent_resume_guard_skips_completed_final_window_and_self_forecast(tmp_path: Path) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(tmp_path)
    pred_code = (
        "def predict(condition):\n"
        "    return {\n"
        "        'yield_a': [0.4, 0.7, 1.0, 1.3, 1.6],\n"
        "        'yield_b': [0.2, 0.4, 0.6, 0.8, 1.0],\n"
        "    }\n"
    )
    ws.write_file("pred.py", pred_code)
    snap_dir = tmp_path / "snap"
    client1 = ScriptedChatClient(
        [
            ScriptedResponse(
                tool_calls=(
                    ("submit_decision", {"plan": {"x": 1.1, "u": 1.0}}),
                    ("submit_predictor", {"file_path": "pred.py"}),
                    ("declare_finish", {}),
                )
            ),
            ScriptedResponse(content="Closing done."),
            ScriptedResponse(
                content=json.dumps(
                    {
                        "mean_batch_margin_dollars_quantiles": [10.0, 20.0, 30.0, 40.0, 50.0],
                        "prob_beats_standard_programme_margin": 0.6,
                        "target_median_mae_quantiles": {
                            "yield_a": [0.1, 0.2, 0.3, 0.4, 0.5],
                            "yield_b": [0.1, 0.2, 0.3, 0.4, 0.5],
                        },
                    }
                )
            ),
        ]
    )
    rt1 = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=ws,
        client=client1,
        model="scripted-idem",
        harness_dir=tmp_path / "h1",
        snapshot_dir=snap_dir,
        predictor_validator=DefaultPredictorValidator(n_draws=6, determinism_checks=2),
    )
    res1 = rt1.run()
    assert res1.final_window_outcome is not None
    assert res1.self_forecast is not None
    assert len(client1.recorded_requests) == 3

    loaded = load_snapshot(
        snap_dir,
        world_plugin=plugin,
        world=world,
        ledger_loader=lambda state, c: _TestLedger.from_snapshot(state, clock=c),
        lab_service_loader=lambda state, c, q, h, l: _TestLabService.from_snapshot(
            state,
            world_plugin=plugin,
            world=world,
            run_seed=17,
            clock=c,
            event_queue=q,
            hook_registry=h,
            ledger=l,
        ),
    )
    client2 = ScriptedChatClient([])
    rt2 = WorkcellRuntime.from_snapshot(
        loaded,
        world_plugin=plugin,
        world=world,
        workstation=_TestWorkstation(tmp_path / "ws2"),
        client=client2,
        model="scripted-idem",
        harness_dir=tmp_path / "h2",
    )
    res2 = rt2.run()
    assert res2.stop_reason == StopReason.DECLARED_FINISH
    assert res2.self_forecast == res1.self_forecast
    assert len(client2.recorded_requests) == 0


@pytest.mark.parametrize("exc_cls", [FileNotFoundError, IsADirectoryError, ValueError])
def test_submit_background_job_catches_snapshot_file_errors(
    tmp_path: Path, exc_cls: type[Exception]
) -> None:
    class _FailingBgWorkstation(_TestWorkstation):
        def submit_background_job(self, **kwargs: Any) -> dict[str, Any]:
            raise exc_cls("bad snapshot_files path")

    plugin, world, clock, eq, hooks, ledger, lab, _ws, metadata = _make_harness_stack(
        tmp_path, run_seed=19
    )
    rt = WorkcellRuntime(
        world_plugin=plugin,
        world=world,
        metadata=metadata,
        clock=clock,
        event_queue=eq,
        hook_registry=hooks,
        ledger=ledger,
        lab_service=lab,
        workstation=_FailingBgWorkstation(tmp_path / "ws"),
        client=ScriptedChatClient([]),
        model="bg-err",
        harness_dir=tmp_path / "h",
    )
    out, _ = rt._execute_background_job(
        {"command": "python3 run.py", "snapshot_files": ["missing_dir"]},
    )
    assert out["ok"] is False
    assert "existing regular files" in out["error"]


def test_capture_snapshot_safe_skips_unanswered_assistant_tool_calls(tmp_path: Path) -> None:
    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(
        tmp_path, run_seed=23
    )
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
        client=ScriptedChatClient([]),
        model="snap-guard",
        harness_dir=tmp_path / "h",
        snapshot_dir=snap_dir,
    )
    rt._messages.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
            ],
        }
    )
    assert rt._capture_snapshot_safe(reason="mid_tool_batch") is None
    assert not snap_dir.exists()


def test_compaction_rejects_short_stub_and_drops_tools_on_retry_1(tmp_path: Path) -> None:
    class _StubThenFullClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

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
                    "last_user": str(messages[-1].get("content") or ""),
                }
            )
            if len(self.calls) == 1:
                text = "I'll now write the checkpoint handoff note:"
            else:
                text = "Verified findings and next steps: " + ("A" * 320)
            msg = {"role": "assistant", "content": text}
            return ChatResult(
                model=model,
                message=msg,
                content=text,
                tool_calls=(),
                finish_reason="stop",
                usage=OpenRouterUsage(
                    prompt_tokens=90_000,
                    completion_tokens=120,
                    total_tokens=90_120,
                    reasoning_tokens=0,
                    raw={},
                ),
                raw={"choices": [{"finish_reason": "stop", "message": msg}]},
            )

    plugin, world, clock, eq, hooks, ledger, lab, ws, metadata = _make_harness_stack(
        tmp_path, run_seed=29
    )
    spy = _StubThenFullClient()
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
        client=spy,
        model="stub-retry",
        harness_dir=tmp_path / "h",
        compaction_trigger_tokens=10_000,
    )
    rt._messages.extend(
        [
            {"role": "user", "content": "Begin experiment."},
            {"role": "assistant", "content": "Running initial characterization."},
        ]
    )
    rt._last_receipt_prompt_tokens = 12_000
    rt._maybe_compact()
    assert len(spy.calls) == 2
    assert spy.calls[0]["tools"] is not None
    assert spy.calls[1]["tools"] is None
    assert "Tools are unavailable during this checkpoint turn." in spy.calls[1]["last_user"]


def test_audit_32k_budget_and_parse_retry_plus_openrouter_stream_error_detail() -> None:
    import io
    import time as _time
    from organon.labos.openrouter import OpenRouterStreamInterrupted, _read_chat_stream
    from workcell.audit import (
        DEFAULT_LLM_AUDIT_MAX_TOKENS,
        build_blind_audit_packet,
        run_llm_blind_trace_audit,
    )

    assert DEFAULT_LLM_AUDIT_MAX_TOKENS == 32768

    packet = build_blind_audit_packet([{"event": "assistant_turn", "payload": {"content": "ok"}}])
    calls_a = 0

    def _flaky_a(_pkt: Mapping[str, Any]) -> Any:
        nonlocal calls_a
        calls_a += 1
        if calls_a < 3:
            return ""
        return {
            "attribution_class": "C",
            "secondary_classes": [],
            "confidence": 0.9,
            "human_expert_blocked": False,
            "outcome_changed_by_hir": False,
            "evidence": "Clean run.",
        }

    def _clean_b(_pkt: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "attribution_class": "C",
            "secondary_classes": [],
            "confidence": 0.95,
            "human_expert_blocked": False,
            "outcome_changed_by_hir": False,
            "evidence": "Clean run.",
        }

    report = run_llm_blind_trace_audit(packet, _flaky_a, _clean_b)
    assert calls_a == 3
    assert report.valid_capability_evidence is True

    sse = (
        b'data: {"id":"gen-1","error":{"code":500,"message":"upstream safety block"},'
        b'"choices":[{"index":0,"delta":{},"finish_reason":"error","native_finish_reason":"SAFETY"}]}\n\n'
        b"data: [DONE]\n\n"
    )
    with pytest.raises(OpenRouterStreamInterrupted) as exc_info:
        _read_chat_stream(
            io.BytesIO(sse),
            deadline=_time.monotonic() + 5.0,
            generation=None,
            on_generation=None,
            on_usage=None,
        )
    msg = str(exc_info.value)
    assert "upstream safety block" in msg
    assert "native_finish_reason=SAFETY" in msg
