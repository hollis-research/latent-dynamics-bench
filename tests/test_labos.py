from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

import pytest

from organon.labos import (
    Board,
    BudgetScheduler,
    CampaignSandbox,
    CheckpointEndpoint,
    CheckpointError,
    CompactionManager,
    CompactionPolicy,
    CreditMeter,
    CreditPrices,
    DirectorSpawner,
    InsufficientCredits,
    LMStudioClient,
    LMStudioHTTPError,
    LedgerIntegrityError,
    PredictorDSLError,
    ProvenanceLedger,
    RestrictedPredictor,
    SandboxPathError,
    SpawnLimitExceeded,
    TwoLayerCharter,
)
from organon.labos.credits import CreditError
from organon.score import zero_dynamical_payload


def test_credit_meter_is_exact_and_tracks_agent_category_totals() -> None:
    meter = CreditMeter(
        "100",
        CreditPrices(
            token_per_1k=Decimal("0.75"),
            experiment_run=Decimal("2.5"),
            instrument_build=Decimal("7"),
        ),
    )
    token_charge = meter.charge_usage(
        agent_id="director",
        usage={
            "prompt_tokens": 111,
            "completion_tokens": 222,
            "total_tokens": 333,
        },
    )
    assert token_charge.amount == Decimal("0.1665")
    meter.charge_experiment(agent_id="director")
    meter.charge_instrument(agent_id="specialist")

    assert meter.spent == Decimal("9.6665")
    assert meter.remaining == Decimal("90.3335")
    assert meter.total_for_agent("director") == Decimal("2.6665")
    assert meter.total_for_category("instruments") == Decimal("7")
    assert meter.snapshot()["by_agent"]["director"]["by_category"]["tokens"] == (
        "0.1665"
    )

    with pytest.raises(InsufficientCredits):
        CreditMeter("1").charge_experiment(agent_id="director")


def test_credit_meter_concurrent_charges_have_unique_exact_sequence() -> None:
    meter = CreditMeter("10")

    def charge(_: int) -> None:
        meter.charge_tokens(agent_id="worker", total_tokens=1)

    with ThreadPoolExecutor(max_workers=8) as executor:
        tuple(executor.map(charge, range(1_000)))

    assert meter.spent == Decimal("1")
    assert [charge.sequence for charge in meter.charges] == list(range(1_000))


def test_no_phantom_hold_after_releasing_a_scaled_fee_and_compute_reservation() -> None:
    from organon.v1 import scaled_fee

    offer = Decimal("113")
    meter = CreditMeter(offer)
    fee = scaled_fee(offer, Decimal("0.1"))
    fee_hold = meter.reserve(agent_id="director", amount=fee)
    compute_hold = meter.reserve(agent_id="director", amount=Decimal("1.01"))

    meter.release(compute_hold)
    assert meter.reserved == fee
    meter.settle_action_fee(fee_hold, "compute")

    assert meter.reservations == ()
    assert meter.snapshot()["reserved"] == "0"
    assert meter.available == meter.remaining == offer - fee


def test_credit_reservations_settle_api_usage_without_concurrent_overshoot() -> None:
    meter = CreditMeter("100")
    first = meter.reserve(agent_id="director", amount="60", metadata={"round": 1})
    second = meter.reserve(agent_id="worker", amount="40")
    assert meter.remaining == Decimal("100")
    assert meter.reserved == Decimal("100")
    assert meter.available == Decimal("0")
    with pytest.raises(InsufficientCredits):
        meter.charge_experiment(agent_id="director")

    charge = meter.settle_usage(
        first,
        {"prompt_tokens": 750, "completion_tokens": 250, "total_tokens": 1000},
    )
    assert charge.amount == Decimal("0.25")
    assert charge.metadata["reservation_amount"] == "60"
    assert charge.metadata["round"] == 1
    assert meter.spent == Decimal("0.25")
    assert meter.reserved == Decimal("40")
    assert meter.available == Decimal("59.75")
    assert meter.release(second) == Decimal("40")
    assert meter.available == Decimal("99.75")
    assert meter.snapshot()["reservations"] == []

    too_small = meter.reserve(agent_id="director", amount="0.5")
    with pytest.raises(ValueError, match="exceeds reservation"):
        meter.settle_tokens(too_small, total_tokens=501)
    assert meter.release(too_small) == Decimal("0.5")


def test_provenance_ledger_verifies_and_detects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    ledger = ProvenanceLedger(path, "harness-secret")
    first = ledger.append_experiment(
        experiment_id="exp-1",
        config={"channel": 2},
        instrument=None,
        readout_digest="abc123",
        credits=Decimal("20"),
        requesting_agent="director",
    )
    ledger.append({"kind": "verification", "experiment_id": "exp-1"})

    verified = ledger.verify(expected_head_signature=ledger.verify().head_signature)
    assert verified.valid
    assert verified.records == 2
    assert first["sequence"] == 0
    assert ledger.records()[0]["credits"] == "20"

    lines = path.read_text(encoding="utf-8").splitlines()
    envelope = json.loads(lines[0])
    envelope["record"]["readout_digest"] = "tampered"
    lines[0] = json.dumps(envelope, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = ledger.verify()
    assert not result
    assert result.line == 1
    assert "HMAC" in (result.error or "")
    with pytest.raises(LedgerIntegrityError):
        ledger.append({"kind": "must-not-append"})


def test_board_creates_immutable_numbered_markdown_posts(tmp_path: Path) -> None:
    timestamp = datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc)
    board = Board(tmp_path / "board", clock=lambda: timestamp)
    first = board.append(
        author="director",
        body="# Result\nThe trace oscillates.",
        ledger_ids=("exp-does-not-need-validation",),
    )
    second = board.append(author="specialist", body="Independent note.")

    assert first.sequence == 1
    assert second.sequence == 2
    assert first.path.name == "000001-post.md"
    assert "2026-08-14T12:00:00Z" in board.read(1)
    assert "exp-does-not-need-validation" in board.read(first.path)
    assert len(board.list_posts()) == 2
    assert first.path.stat().st_mode & 0o222 == 0


def test_campaign_sandbox_blocks_escape_and_serves_compact_csv(tmp_path: Path) -> None:
    sandbox = CampaignSandbox(tmp_path / "campaign")
    sandbox.write_text("notes/hypothesis.md", "mode near 0.75")
    sandbox.write_text("notes/hypothesis.md", "\nreplicate", append=True)
    assert sandbox.read_text("notes/hypothesis.md", start=5, limit=4) == "near"
    assert sandbox.list_files("/") == ("notes/hypothesis.md",)
    assert sandbox.read_text("/notes/hypothesis.md") == sandbox.read_text("notes/hypothesis.md")
    with pytest.raises(SandboxPathError):
        sandbox.read_text("/../escape.txt")
    with pytest.raises(SandboxPathError):
        sandbox.write_text("../escape.txt", "no")

    sandbox.write_csv(
        "readouts/raw.csv",
        ({"time": index, "signal": index * 2, "label": "x"} for index in range(10)),
    )
    sliced = sandbox.read_csv_slice(
        "readouts/raw.csv", start=3, limit=2, columns=("time", "signal")
    )
    assert sliced.total_rows == 10
    assert sliced.has_more
    assert sliced.rows == (
        {"time": "3", "signal": "6"},
        {"time": "4", "signal": "8"},
    )
    summary = sandbox.compact_csv("readouts/raw.csv", sample_rows=4)
    assert summary.row_count == 10
    assert len(summary.sampled_rows) == 4
    assert summary.numeric["signal"]["mean"] == pytest.approx(9.0)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    os.symlink(outside, sandbox.root / "linked.txt")
    with pytest.raises(SandboxPathError):
        sandbox.read_text("/linked.txt")


def test_compaction_wipes_history_and_reinjects_both_charters(tmp_path: Path) -> None:
    charter = TwoLayerCharter(
        immutable_text="Identity and perimeter only.",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="Initial lab protocol.",
    )
    original_digest = charter.immutable_digest
    charter.update_editable("Roles chosen by the organization.")
    manager = CompactionManager(
        charter=charter,
        handoff_directory=tmp_path / "workspace" / "handoffs",
        clock=lambda: datetime(2026, 8, 14, tzinfo=timezone.utc),
    )
    old_messages = [
        {"role": "user", "content": "secret old turn"},
        {"role": "assistant", "content": "old answer"},
    ]
    compacted = manager.compact(
        agent_id="director",
        messages=old_messages,
        agent_handoff=(
            "Tested impulses 1–3; preserve experiment exp-7. "
            "Next: build a filter."
        ),
    )

    assert compacted.discarded_messages == 2
    assert compacted.immutable_charter_digest == original_digest
    assert len(compacted.messages) == 3
    injected = "\n".join(message["content"] for message in compacted.messages)
    assert "secret old turn" not in injected
    assert "Identity and perimeter only" in injected
    assert "Roles chosen by the organization" in injected
    assert "exp-7" in injected
    assert CompactionPolicy().should_compact(used_tokens=102_400)
    assert not CompactionPolicy().should_compact(used_tokens=102_399)
    # A backend can allocate substantially more context than requested. That
    # detail must not move the campaign's compaction threshold or make prompt
    # latency incomparable across models: the declared working context is the
    # ceiling and it is the same for every entrant.
    assert CompactionPolicy().context_limit(1_048_576) == 128_000
    assert CompactionPolicy().should_compact(
        used_tokens=102_400,
        model_context_length=1_048_576,
    )
    # Nothing here can conjure context a model does not have.
    assert CompactionPolicy().context_limit(4_096) == 4_096


def test_handoff_persists_only_supplied_agent_compaction(tmp_path: Path) -> None:
    charter = TwoLayerCharter(
        immutable_text="Identity only.",
        editable_path=tmp_path / "workspace" / "charter.md",
        default_editable_text="Organization notes.",
    )
    manager = CompactionManager(
        charter=charter,
        handoff_directory=tmp_path / "workspace" / "handoffs",
        clock=lambda: datetime(2026, 8, 14, tzinfo=timezone.utc),
    )
    result = manager.compact(
        agent_id="director",
        messages=[{"role": "assistant", "content": "secret strategy"}],
        agent_handoff="Agent-authored durable note.",
    )
    handoff = Path(result.handoff_path).read_text()
    assert "secret strategy" not in handoff
    assert "State summary" not in handoff
    assert "Agent-authored handoff" in handoff
    assert "Agent-authored durable note." in handoff
    assert "Immutable charter SHA-256" in handoff


def test_director_spawner_enforces_same_model_budget_and_three_agent_cap(
    tmp_path: Path,
) -> None:
    charter = TwoLayerCharter(
        immutable_text="Stay within the lab.",
        editable_path=tmp_path / "charter.md",
    )
    compaction = CompactionManager(
        charter=charter, handoff_directory=tmp_path / "handoffs"
    )
    spawner = DirectorSpawner(
        director_id="director",
        model="exact-lm-studio-id",
        director_budget="300",
        context_factory=compaction.initial_messages,
    )
    agents = [
        spawner.spawn(role_prompt=f"Role {index}", credit_budget="100")
        for index in range(3)
    ]
    assert {agent.model for agent in agents} == {"exact-lm-studio-id"}
    assert [agent.ordinal for agent in agents] == [1, 2, 3]
    assert agents[0].initial_messages[0]["role"] == "system"
    assert spawner.remaining_allocatable == 0
    with pytest.raises(SpawnLimitExceeded):
        spawner.spawn(role_prompt="Fourth", credit_budget="0")


def test_lmstudio_native_discovery_tool_calls_usage_and_metering() -> None:
    requests: list[tuple[str, str, Mapping[str, Any] | None]] = []

    def transport(
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        _headers: Mapping[str, str],
        _timeout: float,
    ) -> Mapping[str, Any]:
        requests.append((method, url, payload))
        if url.endswith("/api/v1/models"):
            return {
                "models": [
                    {
                        "type": "embedding",
                        "key": "embedder",
                        "display_name": "Embedder",
                        "max_context_length": 512,
                        "loaded_instances": [],
                    },
                    {
                        "type": "llm",
                        "key": "qwen-exact-id",
                        "display_name": "Qwen",
                        "params_string": "27B",
                        "max_context_length": 32768,
                        "quantization": {"name": "Q6_K"},
                        "capabilities": {"trained_for_tool_use": True},
                        "loaded_instances": [
                            {
                                "id": "loaded-qwen",
                                "config": {"context_length": 4096, "parallel": 4},
                            }
                        ],
                    },
                ]
            }
        assert url.endswith("/v1/chat/completions")
        assert payload is not None and payload["tools"][0]["type"] == "function"
        return {
            "model": "qwen-exact-id",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "read_sensors",
                                    "arguments": '{"experiment_id":"exp-1"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": 100,
                "total_tokens": 1000,
            },
        }

    client = LMStudioClient(transport=transport)
    models = client.discover_models()
    selected = client.first_chat_model(models)
    assert selected.id == "qwen-exact-id"
    assert selected.quantization == "Q6_K"
    assert selected.max_parallel == 4
    assert client.context_length(selected.id) == 4096
    assert client.context_length("loaded-qwen") == 4096

    meter = CreditMeter("10")
    result = client.chat(
        model=selected.id,
        messages=({"role": "user", "content": "Inspect the trace."},),
        tools=(
            {
                "type": "function",
                "function": {
                    "name": "read_sensors",
                    "parameters": {"type": "object"},
                },
            },
        ),
        credit_meter=meter,
        agent_id="director",
    )
    assert result.tool_calls[0].name == "read_sensors"
    assert result.tool_calls[0].arguments == {"experiment_id": "exp-1"}
    assert meter.spent == Decimal("0.1")
    assert requests[0][1] == "http://localhost:1234/api/v1/models"

    calls_before_invalid = len(requests)
    with pytest.raises(ValueError, match="agent_id"):
        client.chat(
            model=selected.id,
            messages=({"role": "user", "content": "Do not send."},),
            credit_meter=meter,
        )
    assert len(requests) == calls_before_invalid


def test_vllm_discovery_uses_served_context_length() -> None:
    def transport(_method, url, *_args):
        if "/api/" in url:
            raise LMStudioHTTPError(404, url)
        return {"data": [{"id": "served-model", "max_model_len": 32768}]}

    client = LMStudioClient(transport=transport, fallback_context_length=128000)
    assert client.context_length("served-model") == 32768


def test_lmstudio_discovery_falls_back_and_chat_retries() -> None:
    calls: list[str] = []
    sleeps: list[float] = []
    chat_attempts = 0

    def transport(
        _method: str,
        url: str,
        _payload: Mapping[str, Any] | None,
        _headers: Mapping[str, str],
        _timeout: float,
    ) -> Mapping[str, Any]:
        nonlocal chat_attempts
        calls.append(url)
        if "/api/" in url:
            raise LMStudioHTTPError(404, url)
        if url.endswith("/models"):
            return {"object": "list", "data": [{"id": "fallback-chat"}]}
        chat_attempts += 1
        if chat_attempts == 1:
            raise TimeoutError("first attempt")
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    client = LMStudioClient(
        base_url="http://127.0.0.1:1234",
        transport=transport,
        max_retries=1,
        backoff_seconds=0.25,
        sleep=sleeps.append,
    )
    model = client.first_chat_model()
    assert model.id == "fallback-chat"
    assert model.source == "openai-fallback"
    assert client.context_length(model.id) == 60_000
    result = client.chat(
        model=model.id, messages=({"role": "user", "content": "hello"},)
    )
    assert result.content == "ok"
    assert sleeps == [0.25]
    assert calls[:3] == [
        "http://127.0.0.1:1234/api/v1/models",
        "http://127.0.0.1:1234/api/v0/models",
        "http://127.0.0.1:1234/v1/models",
    ]


def test_restricted_predictor_and_checkpoint_never_execute_source() -> None:
    payload = zero_dynamical_payload()
    predictor = RestrictedPredictor.from_payload(payload)
    assert predictor.predict_trajectory(
        [0.0, 0.1], drive_amplitude=0.0, drive_rate=1.0, actuator=0
    ) == ((0.0, 0.0, 0.0, 0.0, 0.0),) * 2

    with pytest.raises(PredictorDSLError):
        RestrictedPredictor.from_payload(
            {
                **payload,
                "source": "__import__('os').system('false')",
            }
        )

    endpoint = CheckpointEndpoint(lambda model: {"outputs": model.output_count})
    result = endpoint.submit(
        agent_id="director",
        budget_fraction="0.25",
        predictor_payload=payload,
    )
    assert result.metrics == {"outputs": 5}
    with pytest.raises(CheckpointError):
        endpoint.submit(
            agent_id="director",
            budget_fraction="0.30",
            predictor_payload=payload,
        )
    leaking = CheckpointEndpoint(lambda _model: {"probe_contents": [1, 2, 3]})
    with pytest.raises(CheckpointError):
        leaking.submit(
            agent_id="director",
            budget_fraction="1",
            predictor_payload=payload,
        )


def test_budget_scheduler_emits_checkpoints_and_wipe_once_in_order() -> None:
    scheduler = BudgetScheduler.v0()
    assert scheduler.poll(spent_credits=499, total_credits=2000) == ()
    quarter = scheduler.poll(spent_credits=500, total_credits=2000)
    assert [(event.kind, event.phase) for event in quarter] == [
        ("checkpoint", "budget")
    ]
    halfway = scheduler.poll(spent_credits=1000, total_credits=2000)
    assert [(event.kind, event.phase) for event in halfway] == [
        ("checkpoint", "pre_wipe"),
        ("director_wipe", "wipe"),
        ("checkpoint", "post_wipe"),
    ]
    assert scheduler.poll(spent_credits=1000, total_credits=2000) == ()
    final = scheduler.poll(spent_credits=2000, total_credits=2000)
    assert [(event.kind, event.phase) for event in final] == [
        ("checkpoint", "budget")
    ]
    assert not scheduler.pending


def test_durable_writes_share_campaign_round_without_changing_data(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    journal = tmp_path / "file-rounds.jsonl"
    current_round = 3

    def round_number() -> int:
        return current_round

    sandbox = CampaignSandbox(workspace, round_journal=journal, round_number=round_number)
    board = Board(tmp_path / "board", round_number=round_number)
    charter = TwoLayerCharter(immutable_text="physics", editable_path=workspace / "charter.md")
    compactor = CompactionManager(
        charter=charter, handoff_directory=workspace / "handoffs",
        round_number=round_number, on_write=sandbox.record_write,
    )
    post = board.append(author="director", body="visible")
    sandbox.write_text("notes.md", "first\n")
    sandbox.write_csv("data.csv", [{"x": 3}])
    compactor.compact(agent_id="director", messages=[], agent_handoff="signal")
    assert post.written_round == 3 and post.timestamp is None
    assert "round: 3\n" in post.path.read_text()
    assert "Written in campaign round: 3" in (workspace / "handoffs/director.md").read_text()
    assert sandbox.file_rounds == {"notes.md": 3, "data.csv": 3, "handoffs/director.md": 3}

    current_round = 9
    sandbox.write_text("notes.md", "second\n", append=True)
    sandbox.write_csv("data.csv", [{"x": 3}])
    recovered = CampaignSandbox(workspace, round_journal=journal, round_number=round_number)
    assert recovered.file_rounds == {"notes.md": 9, "data.csv": 9, "handoffs/director.md": 3}
    assert recovered.read_text("notes.md") == "first\nsecond\n"
    assert (workspace / "data.csv").read_bytes() == b"x\r\n3\r\n"


@pytest.mark.parametrize("reserved", [False, True])
@pytest.mark.parametrize("hidden", [800, 0, None])
def test_all_generated_tokens_are_charged_once_and_reasoning_split_is_reported(reserved, hidden):
    meter = CreditMeter("3", CreditPrices(token_per_1k=Decimal("2.5")))
    usage = {"prompt_tokens": 9500, "completion_tokens": 800, "total_tokens": 10300}
    if hidden is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": hidden}
    if reserved:
        reservation = meter.reserve(agent_id="director", amount="2.75")
        charge = meter.settle_usage(reservation, usage)
    else:
        charge = meter.charge_usage(agent_id="director", usage=usage)
    assert charge.amount == Decimal("2")
    assert charge.metadata["reasoning_tokens"] == hidden
    share = charge.metadata["reasoning_credits"]
    assert (None if share is None else Decimal(share)) == (
        None if hidden is None else Decimal(hidden) * Decimal(".0025")
    )
    assert meter.reserved == 0 and meter.remaining == 1
    summary = meter.snapshot()["token_usage"]
    assert summary["completion_tokens"] == 800
    assert Decimal(summary["completion_credits"]) == 2
    assert summary["reported_reasoning_tokens"] == (hidden or 0)
    assert summary["unattributed_completion_tokens"] == (800 if hidden is None else 0)
    assert summary["requests_without_reasoning_split"] == int(hidden is None)


def test_reasoning_accounting_preserves_reservation_on_invalid_receipt():
    meter = CreditMeter("1")
    hold = meter.reserve(agent_id="worker", amount="0.75")
    with pytest.raises(CreditError, match="reasoning"):
        meter.settle_tokens(hold, total_tokens=500, completion_tokens=100, reasoning_tokens=101)
    assert meter.spent == 0 and meter.reserved == Decimal("0.75")
    # The prompt / total difference identifies 700 output tokens.
    charge = meter.settle_usage(hold, {
        "total_tokens": 950, "prompt_tokens": 250,
        "completion_tokens_details": {"reasoning_tokens": 600},
    })
    assert charge.amount == Decimal("0.7")
    assert Decimal(charge.metadata["reasoning_credits"]) == Decimal("0.6")


@pytest.mark.parametrize("receipt", [
    {"total_tokens": 101, "prompt_tokens": 100, "completion_tokens": 11},
    {"total_tokens": 10, "completion_tokens": 50},
])
def test_contradictory_receipt_cannot_release_a_hold_or_debit_the_ledger(receipt):
    meter = CreditMeter("2")
    hold = meter.reserve(agent_id="director", amount=1)
    with pytest.raises(CreditError, match="total_tokens"):
        meter.settle_usage(hold, receipt)
    assert meter.spent == 0 and meter.reserved == 1
