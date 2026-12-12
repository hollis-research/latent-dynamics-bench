import json
from types import SimpleNamespace

import pytest

from organon.round_review import acknowledge, capture_cut, main, queue, write_cut


@pytest.fixture
def run(tmp_path):
    for name in ("transcripts", "harness"):
        (tmp_path / name).mkdir()
    return tmp_path


def cut(run, end, spent):
    artifacts = SimpleNamespace(harness=run / "harness", transcripts=run / "transcripts")
    meter = SimpleNamespace(spent=spent, remaining=100-spent, prices=SimpleNamespace(token_per_1k="2.5"))
    write_cut(artifacts, capture_cut(artifacts, end, meter))


def append(run, actor, tag, payload, second=0):
    with (run / "transcripts" / f"{actor}.jsonl").open("a") as f:
        f.write(json.dumps({"agent_id": actor, "event": tag, "payload": payload,
                            "timestamp": f"2026-12-01T12:00:{second:02d}Z"}) + "\n")


def assistant(run, actor, text=None, calls=(), **usage):
    append(run, actor, "message", {
        "role": "assistant", "content": text,
        "tool_calls": [{"id": call, "function": {"name": "compute"}} for call in calls],
    })
    append(run, actor, "usage", {
        "request_kind": "chat_upper_bound", "finish_reason": "tool_calls",
        "completion_tokens": 10, "reasoning_tokens": 5, **usage,
    })


def reply(run, call, ok):
    append(run, "director", "message", {
        "role": "tool", "name": "compute", "tool_call_id": call, "content": json.dumps({"ok": ok}),
    })


def test_disjoint_windows_include_subagents_and_exclude_live_suffix(run, capsys):
    assistant(run, "director", calls=["a", "b"])
    reply(run, "a", False)
    reply(run, "b", False)
    assistant(run, "director", calls=["a", "c"])
    reply(run, "a", True)
    # c is cancelled at a wipe before execution.
    assistant(run, "director", text="I need to look this up.", finish_reason="length", reasoning_tokens=0)
    assistant(run, "worker", finish_reason="length", reasoning_tokens=None, completion_tokens=None)
    cut(run, 10, 11)
    append(run, "worker", "message", {"role": "user", "content": "handoff"}, 4)
    append(run, "worker", "message", {"role": "assistant", "content": "done"}, 9)
    append(run, "worker", "usage", {"request_kind": "compaction_upper_bound", "finish_reason": "stop",
                                   "reasoning_tokens": 0, "completion_tokens": 1}, 9)
    append(run, "worker", "compaction", {"handoff_source": "agent_compaction_turn"}, 9)
    assistant(run, "new-worker", text="new")
    cut(run, 20, 33)
    assistant(run, "director", text="in flight", finish_reason=None)
    state = queue(run)
    assert state["reviewed_through"] == 0
    first, second = state["pending"]
    assert (first["round_start"], first["round_end"], second["round_start"], second["round_end"]) == (1, 10, 11, 20)
    assert (second["credits_spent_in_window"], second["credits_spent"], second["credits_remaining"]) == ("22", "33", "67")
    assert first["compute"] == dict(calls=4, accepted=1, rejected=2, unanswered_or_unknown=1,
                                    turns_with_compute=2, all_compute_rejected_turns=1,
                                    rejection_rate_of_decided=2/3)
    assert first["research_turns"] == dict(research=4, completion_limit=2, no_tool_call=2, no_visible_output=1,
                                          completion_limit_no_tool_call=2, completion_limit_no_visible_output=1)
    assert first["reported_generated_tokens"] == 30
    assert first["reported_reasoning_tokens"] == 10
    assert first["reported_reasoning_credits"] == "0.025"
    assert first["unknown_split_requests"] == first["unknown_split_requests_missing_completion_tokens"] == 1
    assert first["missing_metadata_responses"]["reasoning_tokens"] == 1
    assert first["missing_metadata_responses"]["completion_tokens"] == 1
    assert second["handoffs"] == dict(completed=1, absent=0, settled_requests=1, retry_requests=0,
                                     measured_seconds=5, requests_missing_seconds=0)
    assert second["research_turns"]["research"] == 1
    assert main(["transcript", str(run), "20"]) == 0
    raw = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {row["agent_id"] for row in raw} == {"worker", "new-worker"}
    assert len(raw) == 6


def test_ack_order_tail_and_stop_independence(run, capsys):
    cut(run, 10, 12)
    cut(run, 13, 16)
    with pytest.raises(ValueError, match="first pending"):
        acknowledge(run, 13, "CLEAR", "Tail reviewed")
    assert main(["acknowledge", str(run), "10", "--verdict", "HARNESS", "--note", "Failure in reply"]) == 0
    assert json.loads(capsys.readouterr().out)["reviewed_through"] == 10
    assert not (run / "harness/operator-stop-request").exists()
    with pytest.raises(ValueError, match="different decision"):
        acknowledge(run, 10, "CLEAR", "Stale duplicate")
    assert main(["queue", str(run)]) == 0
    pending = json.loads(capsys.readouterr().out)["pending"]
    assert [(w["round_start"], w["round_end"]) for w in pending] == [(11, 13)]
    acknowledge(run, 13, "MODEL", "Tail reviewed")
    assert queue(run) == {"campaign": str(run), "reviewed_through": 13, "pending": []}


def test_missing_full_cut_and_truncated_transcript_are_reported(run):
    assistant(run, "director")
    cut(run, 20, 20)
    with pytest.raises(ValueError, match="round cut"):
        queue(run)
    cut(run, 10, 10)
    (run / "transcripts/director.jsonl").write_bytes(b'{"event"')
    with pytest.raises(ValueError, match="incomplete transcript"):
        queue(run)


def test_missing_usage_is_distinct_from_zero_and_legacy_zero_is_unknown(run):
    assistant(run, "director", reasoning_tokens=0, completion_tokens=0)
    append(run, "director", "message", {"role": "assistant", "content": "settlement failed"})
    cut(run, 10, 1)
    window, = queue(run)["pending"]
    assert window["assistant_responses"] == 2
    assert window["reported_generated_tokens"] == window["reported_reasoning_tokens"] == 0
    assert set(window["missing_metadata_responses"].values()) == {1}
    cut_path = run / "harness/review/watch-round-000010.json"
    old = json.loads(cut_path.read_text())
    del old["version"], old["credits_remaining"], old["token_price_per_1k"]
    cut_path.write_text(json.dumps(old))
    # Historical v17.1 records were stored beside checkpoint JSON files.
    cut_path.rename(run / "harness" / cut_path.name)
    cut_path.parent.rmdir()
    window, = queue(run)["pending"]
    assert window["reported_reasoning_tokens"] is None
    assert window["missing_metadata_responses"]["reasoning_tokens"] == 2
    assert window["credits_remaining"] is None
    assert window["reported_reasoning_credits"] is None


def test_only_winning_manual_harness_verdict_can_stop(run, monkeypatch):
    import os
    cut(run, 10, 10)
    with pytest.raises(ValueError, match="HARNESS"):
        acknowledge(run, 10, "MODEL", "Entrant chose to stop", stop=True)
    marker = run / "harness/operator-stop-request"
    real_link = os.link

    def fail_to_publish_marker(src, dst):
        if dst == marker:
            raise OSError("simulated interrupted stop publication")
        real_link(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", fail_to_publish_marker)
        with pytest.raises(OSError, match="interrupted stop"):
            acknowledge(run, 10, "HARNESS", "Trace confirms an undelivered action", stop=True)
    state = queue(run)
    assert state["reviewed_through"] == 0
    assert state["pending"][0]["retry_stop_acknowledgment"]["stop_requested"]
    with pytest.raises(ValueError, match="different decision"):
        acknowledge(run, 10, "CLEAR", "Other reviewer")
    assert not marker.exists()
    acknowledge(run, 10, "HARNESS", "Trace confirms an undelivered action", stop=True)
    assert marker.is_file()
    assert queue(run)["reviewed_through"] == 10


def test_iteration_queue_omits_development_and_lists_unstarted_entrants(tmp_path, capsys):
    iteration = tmp_path / "iteration-1"
    for cell in ("flash", "dev-c"):
        campaign = iteration / cell / "campaign"
        for subdir in ("transcripts", "harness"):
            (campaign / subdir).mkdir(parents=True)
        cut(campaign, 10, 8)
    assert main(["queue", str(iteration), "--wait-seconds", "1"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert list(state["campaigns"]) == ["flash"]
    assert state["awaiting_campaign_dirs"] == ["qwen", "inkling"]
    assert state["campaigns"]["flash"]["pending"][0]["round_end"] == 10


def test_scripted_campaign_emits_settled_ten_and_terminal_tail(tmp_path):
    from organon.campaign import run_model_campaign
    from test_campaign import PassiveClient, _config

    class Client(PassiveClient):
        def context_length(self, model):
            return 8000

    run = run_model_campaign(tmp_path, campaign_id="campaign", model="scripted", config=_config(),
                             client=Client(), max_rounds=13, run_observability_attainment=False)
    root = run.artifacts.root
    pending = queue(root)["pending"]
    assert [(w["round_start"], w["round_end"], w["research_turns"]["research"]) for w in pending] == [
        (1, 10, 10), (11, 13, 3)]
    assert pending[-1]["credits_spent"] == run.scorecard.credits["spent"]
    assert not list(run.artifacts.workspace.rglob("watch-round-*"))
    assert not list(run.artifacts.board.rglob("watch-round-*"))


def test_missing_terminal_cut_is_visible_after_all_existing_windows_reviewed(run):
    cut(run, 10, 10)
    acknowledge(run, 10, "CLEAR", "Reviewed all ten")
    (run / "scorecard.json").write_text(json.dumps({"status": "completed", "telemetry": {"rounds": 23}}))
    state = queue(run)
    assert state["pending"] == []
    assert state["incomplete_review"] == {"last_settled_cut": 10, "terminal_round_count": 23, "unsettled_round": None}


def test_abort_retains_only_settled_prefix(tmp_path, monkeypatch):
    from organon.agent_runtime import AgentRuntime
    from organon.campaign import run_model_campaign
    from test_campaign import PassiveClient, _config

    real_round = AgentRuntime.run_round
    count = 0

    def interrupt_after_three(runtime):
        nonlocal count
        count += 1
        if count == 4:
            runtime.transcripts.append("director", "simulated_partial_round", {})
            raise RuntimeError("interrupted before settlement")
        return real_round(runtime)

    monkeypatch.setattr(AgentRuntime, "run_round", interrupt_after_three)
    result = run_model_campaign(tmp_path, campaign_id="campaign", model="scripted", config=_config(),
                                client=PassiveClient(), max_rounds=8, run_observability_attainment=False)
    state = queue(result.artifacts.root)
    assert state["incomplete_review"] == {"last_settled_cut": 3, "terminal_round_count": 3, "unsettled_round": 4}
    window, = state["pending"]
    _, end = window["transcript_byte_ranges"]["director.jsonl"]
    data = (result.artifacts.transcripts / "director.jsonl").read_bytes()
    assert b"simulated_partial_round" not in data[:end]
    assert b"simulated_partial_round" in data[end:]
    assert b"predictor_frozen" in data[end:]
