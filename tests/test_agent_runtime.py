from __future__ import annotations

import pytest

from dataclasses import replace
from decimal import Decimal
import json
from threading import Barrier

from organon.agent_runtime import AgentRuntime
from organon.artifacts import TranscriptLogger
from organon.labos import (
    ChatResult,
    CompactionManager,
    CompactionPolicy,
    CreditMeter,
    CreditPrices,
    DirectorSpawner,
    TokenUsage,
    ToolCall,
    TwoLayerCharter,
)
from organon.labos.openrouter import OpenRouterStreamInterrupted, OpenRouterUsage


class FakeClient:
    def __init__(self, parties: int) -> None:
        self.barrier = Barrier(parties)

    def context_length(self, model: str) -> int:
        return 100

    def chat(self, **kwargs):
        self.barrier.wait(timeout=2)
        agent = next(
            message["content"].split()[-1]
            for message in kwargs["messages"]
            if message.get("role") == "system" and message.get("content", "").startswith("agent-id ")
        )
        call = ToolCall(
            id=f"call-{agent}",
            name="finish",
            arguments_json='{"summary":"done"}',
            arguments={"summary": "done"},
        )
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments_json},
                }
            ],
        }
        return ChatResult(
            model="model",
            message=message,
            content=None,
            tool_calls=(call,),
            finish_reason="tool_calls",
            usage=TokenUsage(20, 10, 30, {}),
            raw={},
        )


def test_shared_request_allowance_caps_parallel_candidate_admission(tmp_path):
    charter = TwoLayerCharter(immutable_text="fixed", editable_path=tmp_path / "charter.md")
    compactor = CompactionManager(charter=charter, handoff_directory=tmp_path / "handoffs")
    spawner = DirectorSpawner(director_id="director", model="model", director_budget="100",
                              context_factory=lambda role: ({"role": "system", "content": f"agent-id {role}"},))
    for index in range(3):
        spawner.spawn(role_prompt=f"role {index}", credit_budget="20")
    runtime = AgentRuntime(FakeClient(2), CreditMeter("100"), spawner, compactor,
                           CompactionPolicy(working_context_tokens=100, trigger_fraction="0.8"),
                           TranscriptLogger(tmp_path / "transcripts"),
                           lambda *_: {"ok": True, "finished": True}, max_completion_tokens=10,
                           tools_provider=lambda _: [], request_limit=2, compaction_max_tokens=16)
    state = runtime.bootstrap_director("Begin.")
    state.messages.append({"role": "system", "content": "agent-id director"})
    first = runtime.run_round()
    assert first.attempted == ("director", "director.subagent-1") and not first.failed
    assert runtime.requests_used == 2 and not runtime.run_round().attempted


class LargeToolResultClient:
    def __init__(self) -> None:
        self.calls = []

    def context_length(self, model: str) -> int:
        return 8000

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if str(kwargs["messages"][-1].get("content", "")).startswith(
            "You are performing a CONTEXT CHECKPOINT COMPACTION"
        ):
            return ChatResult(
                model="model",
                message={
                    "role": "assistant",
                    "content": "Completed the read. Next inspect the durable artifact.",
                },
                content="Completed the read. Next inspect the durable artifact.",
                tool_calls=(),
                finish_reason="stop",
                usage=TokenUsage(400, 40, 440, {}),
                raw={},
            )
        call = ToolCall(
            id="call-large-read",
            name="read_file",
            arguments_json='{"path":"large.txt"}',
            arguments={"path": "large.txt"},
        )
        return ChatResult(
            model="model",
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments_json,
                        },
                    }
                ],
            },
            content=None,
            tool_calls=(call,),
            finish_reason="tool_calls",
            usage=TokenUsage(100, 10, 110, {}),
            raw={},
        )


class ThoughtOnlyCompactionClient(LargeToolResultClient):
    """A reasoning model that spends its compaction turn thinking.

    ``handoff_turns`` controls how many compaction calls come back with no
    visible content before one finally carries text.
    """

    def __init__(self, silent_handoff_turns: int) -> None:
        super().__init__()
        self.silent_handoff_turns = silent_handoff_turns
        self.handoff_calls = 0

    def chat(self, **kwargs):
        content = str(kwargs["messages"][-1].get("content", ""))
        is_handoff = content.startswith(
            "You are performing a CONTEXT CHECKPOINT COMPACTION"
        ) or content.startswith("Your previous turn returned no visible text")
        if not is_handoff:
            return super().chat(**kwargs)
        self.calls.append(kwargs)
        self.handoff_calls += 1
        if self.handoff_calls <= self.silent_handoff_turns:
            return ChatResult(
                model="model",
                message={"role": "assistant", "content": None, "reasoning_content": "Private reasoning must not become a handoff."},
                content=None,
                tool_calls=(),
                finish_reason="length",
                usage=TokenUsage(400, 40, 440, {}),
                raw={},
            )
        return ChatResult(
            model="model",
            message={"role": "assistant", "content": "Recovered handoff."},
            content="Recovered handoff.",
            tool_calls=(),
            finish_reason="stop",
            usage=TokenUsage(400, 40, 440, {}),
            raw={},
        )


def _thought_only_runtime(tmp_path, client, transport_ceiling=None, context_window=1000,
                          work_tokens=10, handoff_tokens=512, reasoning_tokens=1_536, **runtime_options) -> AgentRuntime:
    charter = TwoLayerCharter(
        immutable_text="immutable boundary",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="editable norms",
    )
    return AgentRuntime(
        client,
        CreditMeter("100"),
        DirectorSpawner(
            director_id="director",
            model="model",
            director_budget="100",
            max_subagents=0,
        ),
        CompactionManager(
            charter=charter,
            handoff_directory=tmp_path / "handoffs",
        ),
        CompactionPolicy(working_context_tokens=context_window, trigger_fraction="0.8"),
        TranscriptLogger(tmp_path / "transcripts"),
        lambda agent_id, name, arguments: {
            "ok": True,
            "path": arguments["path"],
            "content": "x" * 9000,
        },
        max_completion_tokens=work_tokens,
        tools_provider=lambda agent_id: [],
        compaction_max_tokens=handoff_tokens,
        compaction_reasoning_tokens=reasoning_tokens,
        transport_completion_tokens=transport_ceiling,
        **runtime_options,
    )


def test_sampler_applies_to_work_handoff_and_retry(tmp_path):
    client = ThoughtOnlyCompactionClient(silent_handoff_turns=1)
    runtime = _thought_only_runtime(
        tmp_path, client, temperature=1.0, sampling={"top_p": .95, "top_k": 20},
        compaction_sampling={"temperature": .7, "top_p": .8},
    )
    runtime.bootstrap_director("Begin.")
    runtime.run_round()
    work, handoff, retry = client.calls
    assert work["temperature"] == 1.0
    assert work["extra"] == {"top_p": .95, "top_k": 20}
    for request in (handoff, retry):
        assert request["temperature"] == .7
        assert request["extra"] == {"top_p": .8, "top_k": 20, "reasoning": {"effort": "low"}}

def test_qwen_full_window_output_for_work_handoff_and_retry(tmp_path):
    class CountedClient(ThoughtOnlyCompactionClient):
        full_window_output = True

        def count_rendered_prompt(self, payload):
            if any(m["role"] == "tool" for m in payload["messages"]):
                return 850
            return 100 if payload["tool_choice"] == "auto" else 400

    client = CountedClient(silent_handoff_turns=1)
    runtime = _thought_only_runtime(tmp_path, client, transport_ceiling=1000,
                                    temperature=1.0, sampling={"top_p": .95, "top_k": 20})
    runtime.max_completion_tokens = 1000
    state = runtime.bootstrap_director("Begin.")
    assert runtime._reservation_bound(state) == Decimal("0.900")
    assert not runtime.run_round().failed
    assert [call["max_tokens"] for call in client.calls] == [900, 600, 600]
    assert all(call["temperature"] == 1.0 and call["extra"] == {"top_p": .95, "top_k": 20}
               for call in client.calls)
    assert state.compactions == 1
    assert (tmp_path / "handoffs/director.md").read_text().endswith("Recovered handoff.\n")


@pytest.mark.parametrize("first,retry,pending", [
    (18_800, 18_832, False),  # exact floor, including the retry instruction
    (18_812, 18_845, True),   # only the retry would fall below the floor
    (20_100, 20_133, True),   # the first attempt would also fall below it
])
def test_d2_reserves_native_headroom_for_each_handoff(tmp_path, first, retry, pending):
    class CountedClient(ThoughtOnlyCompactionClient):
        full_window_output = True

        def context_length(self, model):
            return 128_000

        def count_rendered_prompt(self, payload):
            messages = payload["messages"]
            if payload["tool_choice"] == "auto":
                return 18_000 if any(m["role"] == "tool" for m in messages) else 7_000
            is_retry = messages[-1] == AgentRuntime._handoff_retry_message()
            if any(m["role"] == "tool" for m in messages):
                return retry if is_retry else first
            return 7_033 if is_retry else 7_000

        def chat(self, **kwargs):
            result = super().chat(**kwargs)
            prompt = self.count_rendered_prompt(kwargs)
            generated = result.usage.completion_tokens
            return replace(result, usage=TokenUsage(prompt, generated, prompt + generated, {}))

    client = CountedClient(silent_handoff_turns=1)
    runtime = _thought_only_runtime(tmp_path, client, transport_ceiling=51_600, context_window=51_600,
                                    work_tokens=51_600, handoff_tokens=4_096, reasoning_tokens=47_504,
                                    handoff_min_output_tokens=32_768)
    state = runtime.bootstrap_director("Begin.")
    assert not runtime.run_round().failed
    assert state.compactions == 1
    first_call, retry_call = client.calls[1:]
    assert [call["max_tokens"] for call in (first_call, retry_call)] == (
        [44_600, 44_567] if pending else [51_600 - first, 51_600 - retry]
    )
    assert all(call["max_tokens"] >= 32_768 for call in (first_call, retry_call))
    assert [m["role"] for m in state.messages[-2:]] == (["assistant", "tool"] if pending else ["system", "user"])


def test_compaction_ceiling_covers_thinking_and_a_silent_turn_is_retried(
    tmp_path,
) -> None:
    """The handoff budget and the scratchpad budget are separate ceilings.

    A single combined limit is not a limit on the handoff at all: a reasoning
    model spends it thinking and returns nothing. The API ceiling must cover
    both, and one thought-only turn must not cost the campaign its context.
    """

    client = ThoughtOnlyCompactionClient(silent_handoff_turns=1)
    runtime = _thought_only_runtime(tmp_path, client)
    state = runtime.bootstrap_director("Begin.")

    runtime.run_round()

    assert state.compactions == 1
    assert state.active is True
    assert state.error is None
    assert client.handoff_calls == 2
    # 512 tokens of handoff text plus 1,536 of headroom for the scratchpad.
    assert client.calls[1]["max_tokens"] == 2048
    assert client.calls[2]["max_tokens"] == 2048
    assert "Recovered handoff." in (tmp_path / "handoffs" / "director.md").read_text()
    transcript = [
        json.loads(line)
        for line in (tmp_path / "transcripts" / "director.jsonl")
        .read_text()
        .splitlines()
    ]
    compaction = [row for row in transcript if row["event"] == "compaction"][-1]
    assert compaction["payload"]["handoff_source"] == "agent_compaction_retry"
    assert compaction["payload"]["handoff_tokens_limit"] == 512
    usage = [row["payload"] for row in transcript if row["event"] == "usage"]
    assert [(row["request_kind"], row["finish_reason"]) for row in usage[1:]] == [
        ("compaction_upper_bound", "length"),
        ("compaction_retry_upper_bound", "stop"),
    ]


def test_handoff_and_retry_respect_transport_ceiling(tmp_path) -> None:
    client = ThoughtOnlyCompactionClient(silent_handoff_turns=1)
    runtime = _thought_only_runtime(tmp_path, client, transport_ceiling=750)
    runtime.bootstrap_director("Begin.")
    runtime.run_round()
    assert [call["max_tokens"] for call in client.calls] == [10, 750, 750]


def test_a_handoff_that_never_arrives_costs_context_not_the_campaign(
    tmp_path,
) -> None:
    """Writing nothing down loses the context; it must not end the run.

    Aborting discards every round already paid for and reports our own output
    ceiling as the entrant's result. The absence is recorded instead.
    """

    client = ThoughtOnlyCompactionClient(silent_handoff_turns=99)
    runtime = _thought_only_runtime(tmp_path, client)
    state = runtime.bootstrap_director("Begin.")

    runtime.run_round()

    assert state.active is True
    assert state.error is None
    assert state.compactions == 1
    transcript = [
        json.loads(line)
        for line in (tmp_path / "transcripts" / "director.jsonl")
        .read_text()
        .splitlines()
    ]
    assert not [row for row in transcript if row["event"] == "compaction_error"]
    assert [row for row in transcript if row["event"] == "compaction_handoff_absent"]
    compaction = [row for row in transcript if row["event"] == "compaction"][-1]
    assert compaction["payload"]["handoff_source"] == "absent"
    handoff = (tmp_path / "handoffs" / "director.md").read_text()
    assert "Private reasoning" not in handoff
    assert "No handoff was produced" in handoff


class SmallNoToolResultClient:
    def context_length(self, model: str) -> int:
        return 8000

    def chat(self, **kwargs):
        return ChatResult(
            model="model",
            message={"role": "assistant", "content": "Continue."},
            content="Continue.",
            tool_calls=(),
            finish_reason="stop",
            usage=TokenUsage(100, 10, 110, {}),
            raw={},
        )


def test_runtime_runs_four_agents_simultaneously_and_reinjects_wipe(tmp_path) -> None:
    charter = TwoLayerCharter(
        immutable_text="immutable boundary",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="editable norms",
    )
    compactor = CompactionManager(
        charter=charter, handoff_directory=tmp_path / "handoffs"
    )

    def contexts(agent_id: str):
        return (
            *compactor.initial_messages(agent_id),
            {"role": "system", "content": f"agent-id {agent_id}"},
        )

    spawner = DirectorSpawner(
        director_id="director",
        model="model",
        director_budget="100",
        context_factory=contexts,
    )
    for index in range(3):
        spawner.spawn(role_prompt=f"role {index}", credit_budget="20")
    meter = CreditMeter("100")
    observed: list[tuple[str, str, int, Decimal]] = []

    def observe(agent_id: str, event: str, round_index: int) -> None:
        observed.append((agent_id, event, round_index, meter.spent))

    def execute(agent_id, name, arguments):
        assert name == "finish"
        return {"ok": True, "finished": True, "summary": arguments["summary"]}

    runtime = AgentRuntime(
        FakeClient(4),
        meter,
        spawner,
        compactor,
        CompactionPolicy(working_context_tokens=8000, trigger_fraction="0.8"),
        TranscriptLogger(tmp_path / "transcripts"),
        execute,
        max_completion_tokens=10,
        tools_provider=lambda agent_id: [],
        event_observer=observe,
    )
    director = runtime.bootstrap_director("agent-id director")
    # The director context must contain a detectable ID just like subagents.
    director.messages.append({"role": "system", "content": "agent-id director"})
    result = runtime.run_round()
    assert set(result.attempted) == {
        "director",
        "director.subagent-1",
        "director.subagent-2",
        "director.subagent-3",
    }
    assert result.tool_calls == 4
    assert meter.spent == Decimal("0.04")
    assert meter.reserved == 0
    assert not runtime.active_states
    assert runtime.get_state("director").finish_summary == "done"
    action_spend = runtime.post_action_spend_telemetry()
    assert action_spend["broad"]["post_action_tokens"] == 0
    assert action_spend["scientific"]["post_action_tokens"] == 40
    assert action_spend["scientific"]["fraction"] == 1.0

    expected_events: list[tuple[str, str, int, Decimal]] = []
    for ordinal, agent_id in enumerate(
        (
            "director",
            "director.subagent-1",
            "director.subagent-2",
            "director.subagent-3",
        ),
        start=1,
    ):
        spent = Decimal("0.01") * ordinal
        expected_events.extend(
            [
                (agent_id, "tokens_settled", 1, spent),
                (agent_id, "before_tool:finish", 1, spent),
                (agent_id, "after_tool:finish", 1, spent),
                (agent_id, "agent_boundary", 1, spent),
            ]
        )
    assert observed == expected_events

    handoff = tmp_path / "handoffs" / "director.md"
    durable_notes = b"# Durable handoff\n\nPrior result: 42.\n"
    handoff.write_bytes(durable_notes)
    discarded = len(runtime.get_state("director").messages)
    runtime.wipe_director()
    wiped = runtime.get_state("director")
    assert handoff.read_bytes() == durable_notes
    combined = "\n".join(str(message.get("content", "")) for message in wiped.messages)
    assert "LAYER 1" in combined
    assert "LAYER 2" in combined
    assert "agent-authored handoff" in combined
    assert "Prior result: 42." in combined
    transcript = [
        json.loads(line)
        for line in (tmp_path / "transcripts" / "director.jsonl")
        .read_text()
        .splitlines()
    ]
    wipe_event = transcript[-1]
    assert wipe_event["event"] == "scheduled_wipe"
    assert wipe_event["payload"] == {
        "handoff_path": str(handoff),
        "discarded": discarded,
    }


def test_boundary_wipe_skips_compaction_and_does_not_create_handoff(tmp_path) -> None:
    charter = TwoLayerCharter(
        immutable_text="immutable boundary",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="editable norms",
    )
    compactor = CompactionManager(
        charter=charter,
        handoff_directory=tmp_path / "handoffs",
    )
    spawner = DirectorSpawner(
        director_id="director",
        model="model",
        director_budget="100",
        max_subagents=0,
    )
    runtime: AgentRuntime

    def observe(agent_id: str, event: str, round_index: int) -> None:
        assert round_index == 1
        if agent_id == "director" and event == "agent_boundary":
            runtime.wipe_director()

    runtime = AgentRuntime(
        FakeClient(1),
        CreditMeter("100"),
        spawner,
        compactor,
        # The returned prompt usage is above this threshold. A boundary wipe
        # must suppress the otherwise-due normal compaction.
        CompactionPolicy(working_context_tokens=100, trigger_fraction="0.1"),
        TranscriptLogger(tmp_path / "transcripts"),
        lambda agent_id, name, arguments: {
            "ok": True,
            "finished": True,
            "summary": arguments["summary"],
        },
        max_completion_tokens=10,
        tools_provider=lambda agent_id: [],
        event_observer=observe,
    )
    director = runtime.bootstrap_director("Begin.")
    director.messages.append({"role": "system", "content": "agent-id director"})
    handoff = tmp_path / "handoffs" / "director.md"
    assert not handoff.exists()

    runtime.run_round()

    assert not handoff.exists()
    assert director.wipes == 1
    assert director.compactions == 0
    transcript = [
        json.loads(line)
        for line in (tmp_path / "transcripts" / "director.jsonl")
        .read_text()
        .splitlines()
    ]
    assert transcript[-1]["payload"]["handoff_path"] is None


def test_large_new_tool_result_compacts_before_the_next_request(tmp_path) -> None:
    charter = TwoLayerCharter(
        immutable_text="immutable boundary",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="editable norms",
    )
    compactor = CompactionManager(
        charter=charter,
        handoff_directory=tmp_path / "handoffs",
    )
    spawner = DirectorSpawner(
        director_id="director",
        model="model",
        director_budget="100",
        max_subagents=0,
    )
    client = LargeToolResultClient()
    runtime = AgentRuntime(
        client,
        CreditMeter("100"),
        spawner,
        compactor,
        CompactionPolicy(working_context_tokens=1000, trigger_fraction="0.8"),
        TranscriptLogger(tmp_path / "transcripts"),
        lambda agent_id, name, arguments: {
            "ok": True,
            "path": arguments["path"],
            "content": "x" * 9000,
        },
        max_completion_tokens=10,
        tools_provider=lambda agent_id: [],
        status_provider=lambda agent_id: {
            "team": {"formation_complete": True},
            "predictor": {"current_source": "agent_submission"},
        },
        dev_recovery_scaffolding=True,
    )
    state = runtime.bootstrap_director("Begin.")

    runtime.run_round()

    assert state.compactions == 1
    assert len(client.calls) == 2
    assert client.calls[1]["messages"][-1]["role"] == "user"
    assert "CONTEXT CHECKPOINT COMPACTION" in client.calls[1]["messages"][-1]["content"]
    assert client.calls[1]["tool_choice"] == "none"
    assert client.calls[1]["max_tokens"] == 512
    assert (tmp_path / "handoffs" / "director.md").is_file()
    assert all("x" * 9000 not in str(message) for message in state.messages)
    assert state.messages[-1] == {
        "role": "user",
        "content": (
            "Continue the research program from the compacted durable handoff. "
            "Use the available laboratory tools to take the next useful action."
        ),
    }
    assert any(
        "AUTHORITATIVE CAMPAIGN STATUS" in str(message.get("content", ""))
        and '"formation_complete": true' in str(message.get("content", ""))
        for message in state.messages
    )


def test_benchmark_compaction_adds_no_summary_status_or_action_nudge(tmp_path) -> None:
    charter = TwoLayerCharter(
        immutable_text="immutable boundary",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="Agent-authored durable note.",
    )
    compactor = CompactionManager(
        charter=charter,
        handoff_directory=tmp_path / "handoffs",
    )
    spawner = DirectorSpawner(
        director_id="director",
        model="model",
        director_budget="100",
        max_subagents=0,
    )
    client = LargeToolResultClient()
    meter = CreditMeter("100")
    runtime = AgentRuntime(
        client,
        meter,
        spawner,
        compactor,
        CompactionPolicy(working_context_tokens=1000, trigger_fraction="0.8"),
        TranscriptLogger(tmp_path / "transcripts"),
        lambda agent_id, name, arguments: {
            "ok": True,
            "path": arguments["path"],
            "content": "secret strategy " + "x" * 9000,
        },
        max_completion_tokens=10,
        tools_provider=lambda agent_id: [],
        status_provider=lambda agent_id: {"strategy": "harness conclusion"},
        dev_recovery_scaffolding=False,
    )
    state = runtime.bootstrap_director("Begin.")

    runtime.run_round()

    combined = "\n".join(str(message.get("content", "")) for message in state.messages)
    handoff = (tmp_path / "handoffs" / "director.md").read_text()
    assert "secret strategy" not in combined
    assert "harness conclusion" not in combined
    assert "Take a new useful action" not in combined
    assert "Continue the research program" not in combined
    assert state.messages[-1]["role"] == "user"
    assert "Completed the read" in state.messages[-1]["content"]
    assert "State summary" not in handoff
    assert "Agent-authored handoff" in handoff
    assert "Agent-authored durable note." in combined
    assert [
        charge["metadata"]["kind"] for charge in meter.snapshot()["charges"]
    ] == ["chat_upper_bound", "compaction_upper_bound"]


def test_static_charter_bytes_do_not_force_repeated_compaction(tmp_path) -> None:
    charter = TwoLayerCharter(
        immutable_text="x" * 2000,
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="editable norms",
    )
    compactor = CompactionManager(
        charter=charter,
        handoff_directory=tmp_path / "handoffs",
    )
    spawner = DirectorSpawner(
        director_id="director",
        model="model",
        director_budget="100",
        max_subagents=0,
    )
    runtime = AgentRuntime(
        SmallNoToolResultClient(),
        CreditMeter("100"),
        spawner,
        compactor,
        CompactionPolicy(working_context_tokens=1000, trigger_fraction="0.8"),
        TranscriptLogger(tmp_path / "transcripts"),
        lambda agent_id, name, arguments: {"ok": True},
        max_completion_tokens=10,
        tools_provider=lambda agent_id: [],
    )
    state = runtime.bootstrap_director("Begin.")

    runtime.run_round()

    assert state.compactions == 0


def test_consecutive_no_progress_turns_receive_recovery_then_stop(tmp_path) -> None:
    charter = TwoLayerCharter(
        immutable_text="immutable boundary",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="editable norms",
    )
    compactor = CompactionManager(
        charter=charter,
        handoff_directory=tmp_path / "handoffs",
    )
    spawner = DirectorSpawner(
        director_id="director",
        model="model",
        director_budget="100",
        max_subagents=0,
    )
    runtime = AgentRuntime(
        SmallNoToolResultClient(),
        CreditMeter("100"),
        spawner,
        compactor,
        CompactionPolicy(working_context_tokens=8000, trigger_fraction="0.8"),
        TranscriptLogger(tmp_path / "transcripts"),
        lambda agent_id, name, arguments: {"ok": True},
        max_completion_tokens=10,
        tools_provider=lambda agent_id: [],
        max_stalled_turns=3,
    )
    state = runtime.bootstrap_director("Begin.")

    first = runtime.run_round()
    second = runtime.run_round()
    third = runtime.run_round()

    assert first.failed == {}
    assert second.failed == {}
    assert third.failed["director"].startswith("stalled_no_progress")
    assert state.active is False
    assert state.stalled_rounds == 3
    recoveries = [
        message
        for message in state.messages
        if "No useful tool result" in str(message.get("content", ""))
    ]
    assert len(recoveries) == 2


def test_replay_encodes_only_malformed_rejected_calls(tmp_path):
    from copy import deepcopy
    from organon.labos.lmstudio import LMStudioClient

    raw = '{"path":"a\\n\\\"b"'
    arguments = [raw, '{"path":"ok"}', raw, '[]', raw]
    names = ["read_file", "read_file", "read_file", "read_file", "campaign_status"]
    calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": arg}}
        for i, (name, arg) in enumerate(zip(names, arguments))
    ]
    message = {"role": "assistant", "content": "run", "tool_calls": calls}
    original = deepcopy(message)
    requests = []

    class Client:
        def context_length(self, model):
            return 8000

        def chat(self, **kwargs):
            requests.append(deepcopy(kwargs["messages"]))
            reply = message if len(requests) == 1 else {"role": "assistant", "content": "done"}
            return ChatResult("model", reply, reply["content"], LMStudioClient._parse_tool_calls(reply),
                              "stop", TokenUsage(20, 10, 30, {}), {})

    runtime = _thought_only_runtime(tmp_path, Client())
    executions = []

    def execute(agent, name, args):
        executions.append((name, args))
        return {"ok": bool(args) or name == "campaign_status"}

    runtime.tool_executor = execute
    runtime.bootstrap_director("Begin.")
    runtime.run_round()
    runtime.run_round()
    history = requests[1]
    sent = next(m for m in history if m.get("tool_calls"))
    replay = deepcopy(original)
    for i in (0, 2):
        replay["tool_calls"][i]["function"]["arguments"] = json.dumps({"_raw_arguments": raw}, separators=(",", ":"))
    assert sent == replay
    assert executions == list(zip(names, [{}, {"path": "ok"}, {}, {}, {}]))
    assert [json.loads(m["content"])["ok"] for m in history if m["role"] == "tool"] == [False, True, False, False, True]
    assert message == original
    log = [json.loads(line) for line in (tmp_path / "transcripts/director.jsonl").read_text().splitlines()]
    assert any(row["event"] == "message" and row["payload"] == original for row in log)
    assert [row["payload"]["index"] for row in log if row["event"] == "rejected_argument_replay"] == [0, 2]


@pytest.mark.parametrize("intrinsically_too_large", [False, True])
def test_one_large_tool_batch_uses_full_handoff_cap_and_is_delivered_once(tmp_path, intrinsically_too_large):
    class CountedClient(LargeToolResultClient):
        def count_rendered_prompt(self, payload):
            has_reply = any(m["role"] == "tool" for m in payload["messages"])
            if has_reply:
                has_handoff = any("Completed the read." in str(m.get("content")) for m in payload["messages"])
                if intrinsically_too_large or not has_handoff:
                    return 850
                return 400 if payload["tool_choice"] == "none" else 100
            return 400 if payload["tool_choice"] == "none" else 100

    client = CountedClient()
    runtime = _thought_only_runtime(tmp_path, client, transport_ceiling=500)
    state = runtime.bootstrap_director("Begin.")
    run = runtime.run_round()
    assert run.failed == {}
    assert [call["max_tokens"] for call in client.calls] == [10, 500]
    assert all(m["role"] != "tool" for m in client.calls[-1]["messages"])
    assert [m["role"] for m in state.messages[-2:]] == ["assistant", "tool"]
    assert state.messages[-2]["tool_calls"][0]["id"] == state.messages[-1]["tool_call_id"]
    assert "x" * 9000 in state.messages[-1]["content"]
    assert "x" * 9000 not in (tmp_path / "handoffs/director.md").read_text()
    again = runtime.run_round()
    if intrinsically_too_large:
        assert "before work" in again.failed["director"]
        assert len(client.calls) == 2
    else:
        assert again.failed == {}
        assert len(client.calls) >= 3
        assert client.calls[2]["messages"][-1]["role"] == "tool"
    runtime.wipe_director()
    assert all(m["role"] != "tool" for m in state.messages)


def test_verified_short_prompt_avoids_false_byte_size_trigger(tmp_path):
    class CountedClient(LargeToolResultClient):
        def count_rendered_prompt(self, payload):
            return 100

    client = CountedClient()
    runtime = _thought_only_runtime(tmp_path, client, transport_ceiling=500)
    state = runtime.bootstrap_director("Begin.")
    run = runtime.run_round()
    assert not run.failed and state.compactions == 0
    assert len(client.calls) == 1


def test_unmatched_backend_count_settles_the_call_and_fails_the_round(tmp_path):
    class CountedClient(LargeToolResultClient):
        def count_rendered_prompt(self, payload):
            return 97

    client = CountedClient()
    runtime = _thought_only_runtime(tmp_path, client, transport_ceiling=500)
    runtime.bootstrap_director("Begin.")
    run = runtime.run_round()
    assert "counted 97 prompt tokens, backend reported 100" in run.failed["director"]
    assert runtime.meter.spent > 0
    assert run.tool_calls == 0


@pytest.mark.parametrize("rendered", [99, 101])
def test_single_token_prompt_count_difference_is_logged_and_billed(tmp_path, rendered):
    class CountedClient(LargeToolResultClient):
        def count_rendered_prompt(self, payload):
            return rendered

    runtime = _thought_only_runtime(tmp_path, CountedClient(), transport_ceiling=500)
    runtime.bootstrap_director("Begin.")
    assert not runtime.run_round().failed
    events = [json.loads(line) for line in (tmp_path / "transcripts/director.jsonl").read_text().splitlines()]
    differences = [e["payload"] for e in events if e["event"] == "prompt_count_within_tolerance"]
    assert differences == [{"rendered": rendered, "provider": 100, "tolerance_tokens": 1}]
    assert runtime.meter.spent > 0


@pytest.mark.parametrize("rendered,provider,accepted", [
    (96_166, 96_156, True), (101_770, 101_761, True),
    (100, 98, False), (131_072, 131_008, True), (131_072, 131_007, False),
    (100_000, 100_001, True), (100_000, 100_002, False),
])
def test_conservative_rendered_count_tolerance(rendered, provider, accepted):
    from organon.config import prompt_count_tolerance
    assert (abs(rendered - provider) <= prompt_count_tolerance(rendered, provider)) is accepted


def test_long_conservative_overcount_delivers_the_paid_tool_call(tmp_path):
    class CountedClient(LargeToolResultClient):
        def context_length(self, model):
            return 128_000

        def count_rendered_prompt(self, payload):
            return 96_166

        def chat(self, **kwargs):
            return replace(super().chat(**kwargs), usage=TokenUsage(96_156, 10, 96_166, {}))

    runtime = _thought_only_runtime(tmp_path, CountedClient(), transport_ceiling=500)
    runtime.compaction_policy = CompactionPolicy(working_context_tokens=128_000, trigger_fraction="0.8")
    runtime.bootstrap_director("Begin.")
    result = runtime.run_round()
    assert not result.failed and result.tool_calls == 1
    rows = list(map(json.loads, (tmp_path / "transcripts/director.jsonl").read_text().splitlines()))
    warnings = [r["payload"] for r in rows if r["event"] == "prompt_count_within_tolerance"]
    assert warnings == [{"rendered": 96_166, "provider": 96_156, "tolerance_tokens": 46}]
    assert runtime.meter.spent == Decimal("0.010")


def test_campaign_client_cannot_charge_an_undifferentiated_total_as_output(tmp_path):
    class AmbiguousClient(LargeToolResultClient):
        def chat(self, **kwargs):
            result = super().chat(**kwargs)
            return replace(result, usage=TokenUsage(None, None, 100, {}))

    runtime = _thought_only_runtime(tmp_path, AmbiguousClient(), transport_ceiling=500)
    runtime.bootstrap_director("Begin.")
    run = runtime.run_round()
    assert "omitted required completion usage" in run.failed["director"]
    assert runtime.meter.spent == 0 and runtime.meter.reserved == 0
    assert run.tool_calls == 0


def test_separate_inference_meter_charges_reasoning_once(tmp_path):
    class ThinkingClient(FakeClient):
        def chat(self, **kwargs):
            response = super().chat(**kwargs)
            return replace(response, usage=TokenUsage(800, 10, 810, reasoning_tokens=7))

    inference = CreditMeter("10", CreditPrices(token_per_1k=Decimal(1000)))
    runtime = _thought_only_runtime(tmp_path, ThinkingClient(1), inference_meter=inference)
    director = runtime.bootstrap_director("Begin.")
    director.messages.append({"role": "system", "content": "agent-id director"})
    assert not runtime.run_round().failed

    assert runtime.meter.spent == 0
    assert runtime.meter.available == 100
    assert inference.spent == 10
    assert inference.reserved == 0
    assert inference.available == 0
    charge, = inference.snapshot()["charges"]
    assert charge["metadata"]["reasoning_tokens"] == 7
    assert runtime.post_action_spend_telemetry()["scientific"]["post_action_tokens"] == 10


@pytest.mark.parametrize("verified", [True, False])
def test_stream_failure_accounts_only_verified_inference(tmp_path, verified):
    class InterruptedClient(FakeClient):
        def chat(self, **kwargs):
            error = OpenRouterStreamInterrupted("missing stream terminator")
            if verified:
                error.verified_usage = OpenRouterUsage(100, 9, 109, reasoning_tokens=8)
            raise error

    inference = CreditMeter("10", CreditPrices(token_per_1k=Decimal(1000)))
    runtime = _thought_only_runtime(tmp_path, InterruptedClient(1), inference_meter=inference)
    runtime.bootstrap_director("Begin.")
    round_result = runtime.run_round()
    assert "missing stream terminator" in round_result.failed["director"]
    assert round_result.tool_calls == 0
    assert runtime.meter.spent == 0
    assert inference.spent == (9 if verified else 0)
    assert inference.reserved == 0
