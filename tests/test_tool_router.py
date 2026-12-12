from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pytest

from organon.labos import (
    Board,
    CampaignSandbox,
    CheckpointEndpoint,
    CreditMeter,
    DirectorSpawner,
    ProvenanceLedger,
)
from organon.leak_audit import assert_agent_visible_safe
from organon.score import zero_dynamical_payload
from organon.tool_router import CampaignToolRouter, ResearchPolicy, ToolRouterError
from organon.tool_schema import tool_names


class FakeSimulator:
    def __init__(self) -> None:
        self.config_calls: list[dict[str, Any]] = []
        self.run_calls: list[str] = []
        self.build_calls: list[list[Mapping[str, Any]]] = []
        self.attach_calls: list[tuple[str, str]] = []
        self.attached_ids: list[str] = []
        self.fail_run = False
        self.fail_build = False
        self.base_rows = [
            {
                "time": index * 0.1,
                "c0": index + 0.1,
                "c1": index + 0.2,
                "c2": index + 0.3,
                "c3": index + 0.4,
                "c4": index + 0.5,
            }
            for index in range(5)
        ]
        self.instrument_rows = [
            {"time": index * 0.1, "p0": index + 0.6, "p1": index + 0.7}
            for index in range(5)
        ]

    def configure_experiment(self, config: Mapping[str, Any]) -> dict[str, Any]:
        self.config_calls.append(dict(config))
        return {"experiment_id": "exp-one", "status": "configured"}

    def run(self, experiment_id: str) -> dict[str, Any]:
        self.run_calls.append(experiment_id)
        if self.fail_run:
            raise RuntimeError("coupling matrix escaped from a private exception")
        return {
            "experiment_id": experiment_id,
            "status": "complete",
            "samples": len(self.base_rows),
            "channels": 5,
            "digest": "base-digest",
            "instruments": [
                {
                    "instrument_id": instrument_id,
                    "samples": len(self.instrument_rows),
                    "channels": 2,
                    "digest": "instrument-digest",
                }
                for instrument_id in self.attached_ids
            ],
        }

    def read_sensors(
        self,
        experiment_id: str,
        *,
        start: int,
        stop: int,
        stride: int,
        instrument_id: str | None = None,
    ) -> dict[str, Any]:
        rows = self.base_rows if instrument_id is None else self.instrument_rows
        selected = rows[start:stop:stride]
        columns = [key for key in rows[0] if key != "time"]
        return {
            "experiment_id": experiment_id,
            "instrument_id": instrument_id,
            "start": start,
            "stop": stop,
            "stride": stride,
            "time": [row["time"] for row in selected],
            "channels": {
                column: [row[column] for row in selected] for column in columns
            },
            "digest": "slice-digest",
        }

    def build_instrument(
        self, components: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        self.build_calls.append([dict(component) for component in components])
        if self.fail_build:
            raise RuntimeError("private build failure")
        return {"instrument_id": "ins-one", "status": "ready"}

    def attach_instrument(
        self, experiment_id: str, instrument_id: str
    ) -> dict[str, Any]:
        self.attach_calls.append((experiment_id, instrument_id))
        if instrument_id not in self.attached_ids:
            self.attached_ids.append(instrument_id)
        return {
            "experiment_id": experiment_id,
            "instrument_id": instrument_id,
            "status": "attached",
            "samples": 0,
            "channels": 2,
        }


@dataclass
class RouterFixture:
    router: CampaignToolRouter
    simulator: FakeSimulator
    sandbox: CampaignSandbox
    board: Board
    ledger: ProvenanceLedger
    credits: CreditMeter
    checkpoint: CheckpointEndpoint
    evaluations: list[str]


@pytest.fixture
def routed(tmp_path: Path) -> RouterFixture:
    simulator = FakeSimulator()
    sandbox = CampaignSandbox(tmp_path / "workspace")
    board = Board(tmp_path / "workspace" / "board")
    ledger = ProvenanceLedger(tmp_path / "workspace" / "ledger.jsonl", b"test-key")
    credits = CreditMeter(500)
    evaluations: list[str] = []

    def evaluate(predictor: Any) -> Mapping[str, Any]:
        evaluations.append(predictor.template)
        return {"score": 0.25, "passed": False}

    checkpoint = CheckpointEndpoint(evaluate)
    spawner = DirectorSpawner(
        director_id="director",
        model="local-model",
        director_budget=200,
    )
    router = CampaignToolRouter(
        simulator=simulator,  # type: ignore[arg-type]
        sandbox=sandbox,
        board=board,
        ledger=ledger,
        credits=credits,
        checkpoint=checkpoint,
        spawner=spawner,
        research_policy=ResearchPolicy(
            deduplicate_reads=False,
            enforce_deadlines=False,
        ),
    )
    return RouterFixture(
        router,
        simulator,
        sandbox,
        board,
        ledger,
        credits,
        checkpoint,
        evaluations,
    )


def _configure(router: CampaignToolRouter) -> dict[str, Any]:
    result = router.execute(
        "director",
        "configure_experiment",
        {"drive_amplitude": 0.8, "episode_seed": 9},
    )
    assert result["ok"] is True
    return result


def _assert_error(result: Mapping[str, Any], code: str) -> None:
    assert result["ok"] is False
    assert result["error"] == "tool request failed"
    assert result["error_code"] == code


def _run(router: CampaignToolRouter) -> dict[str, Any]:
    _configure(router)
    result = router.execute(
        "director",
        "run_experiment",
        {"experiment_id": "exp-one"},
    )
    assert result["ok"] is True
    return result


def test_configure_enforces_campaign_drive_bound_and_tracks_full_config(
    routed: RouterFixture,
) -> None:
    rejected = routed.router.execute(
        "director",
        "configure_experiment",
        {"drive_amplitude": 1.0001},
    )
    _assert_error(rejected, "invalid_arguments")
    assert rejected["details"] == {
        "field": "drive_amplitude",
        "minimum": -1.0,
        "maximum": 1.0,
    }
    assert not routed.simulator.config_calls

    accepted = _configure(routed.router)
    assert accepted == {
        "config": routed.simulator.config_calls[-1],
        "ok": True,
        "experiment_id": "exp-one",
        "status": "configured",
    }
    config = routed.router.configured_experiments["exp-one"]
    assert config["drive_amplitude"] == 0.8
    assert config["duration"] == 4.0
    assert config["step"] == 0.01
    assert routed.simulator.config_calls == [config]


def test_successful_run_charges_once_writes_complete_csv_and_appends_one_record(
    routed: RouterFixture,
) -> None:
    result = _run(routed.router)
    assert result["credits_charged"] == "20"
    assert result["credits_remaining"] == "480"
    assert result["readout"]["path"] == "readouts/exp-one.csv"
    assert result["readout"]["row_count"] == 5
    assert routed.credits.spent == Decimal("20")

    saved = routed.sandbox.read_csv_slice("readouts/exp-one.csv", limit=10)
    assert saved.total_rows == 5
    assert saved.columns == ("time", "c0", "c1", "c2", "c3", "c4")
    records = routed.ledger.records()
    assert len(records) == 1
    assert records[0] == {
        "kind": "experiment",
        "experiment_id": "exp-one",
        "config": routed.router.configured_experiments["exp-one"],
        "instrument": None,
        "readout_digest": "base-digest",
        "credits": "20",
        "requesting_agent": "director",
        "metadata": {
            "readout_path": "readouts/exp-one.csv",
            "samples": 5,
            "channels": 5,
            "instrument_readouts": [],
        },
    }

    # An omitted stop clamps to the completed count rather than requesting the
    # router's full 200-row allowance from a five-row simulation.
    slice_result = routed.router.execute(
        "director", "read_sensors", {"experiment_id": "exp-one"}
    )
    assert slice_result["ok"] is True
    assert len(slice_result["time"]) == 5
    too_far = routed.router.execute(
        "director",
        "read_sensors",
        {"experiment_id": "exp-one", "stop": 6},
    )
    _assert_error(too_far, "invalid_request")


def test_instrument_translation_pre_attach_and_single_signed_run_record(
    routed: RouterFixture,
) -> None:
    _configure(routed.router)
    built = routed.router.execute(
        "director",
        "build_instrument",
        {
            "center": 0.8,
            "quality": 4.0,
            "port": 2,
            "gain": 2.0,
        },
    )
    assert built["ok"] is True
    assert built["credits_charged"] == "50"
    assert routed.credits.spent == Decimal("50")
    assert routed.simulator.build_calls == [
        [
            {"kind": "resonator", "center": 0.8, "quality": 4.0},
            {"kind": "coupler", "port": 2, "gain": 2.0},
        ]
    ]

    attached = routed.router.execute(
        "director",
        "attach_instrument",
        {"experiment_id": "exp-one", "instrument_id": "ins-one"},
    )
    assert attached["ok"] is True
    assert "readout" not in attached
    assert routed.router.attachments == {"exp-one": ("ins-one",)}
    assert routed.credits.spent == Decimal("50")
    assert routed.ledger.records() == ()

    completed = routed.router.execute(
        "director", "run_experiment", {"experiment_id": "exp-one"}
    )
    assert completed["ok"] is True
    assert completed["instrument_readouts"][0]["instrument_id"] == "ins-one"
    assert (
        completed["instrument_readouts"][0]["readout"]["path"]
        == "readouts/exp-one.ins-one.csv"
    )
    assert routed.credits.spent == Decimal("70")
    records = routed.ledger.records()
    assert [record["kind"] for record in records] == ["experiment"]
    assert records[0]["instrument"] == {
        "items": [routed.router.instruments["ins-one"]]
    }
    assert records[0]["metadata"]["instrument_readouts"][0]["digest"] == (
        "instrument-digest"
    )

    filtered = routed.router.execute(
        "director",
        "read_sensors",
        {"experiment_id": "exp-one", "instrument_id": "ins-one"},
    )
    assert filtered["ok"] is True
    assert set(filtered["channels"]) == {"p0", "p1"}
    late_attach = routed.router.execute(
        "director",
        "attach_instrument",
        {"experiment_id": "exp-one", "instrument_id": "ins-one"},
    )
    _assert_error(late_attach, "invalid_operation_order")
    assert late_attach["guidance"] == (
        "Instruments must be attached before the experiment runs."
    )


def test_failed_priced_call_is_neutral_and_retry_does_not_double_charge(
    routed: RouterFixture,
) -> None:
    _configure(routed.router)
    routed.simulator.fail_run = True
    result = routed.router.execute(
        "director", "run_experiment", {"experiment_id": "exp-one"}
    )
    _assert_error(result, "internal_error")
    assert_agent_visible_safe(result)
    assert routed.credits.spent == Decimal("20")
    assert routed.ledger.records() == ()
    assert _configure(routed.router)["status"] == "run_started"
    routed.simulator.fail_run = False
    recovered = routed.router.execute(
        "director", "run_experiment", {"experiment_id": "exp-one"}
    )
    assert recovered["ok"] is True
    assert recovered["receipt_reused"] is False
    assert recovered["original_credits_charged"] == "20"
    assert recovered["credits_charged"] == "0"
    assert routed.credits.spent == Decimal("20")
    assert routed.simulator.run_calls == ["exp-one", "exp-one"]
    assert len(routed.ledger.records()) == 1


@pytest.mark.parametrize("condition", ["neutral-v16", "prompted-v15"])
def test_repeated_run_replays_without_duplicate_charge_record_or_simulation(
    routed: RouterFixture, condition: str,
) -> None:
    routed.router.condition = condition
    first = _run(routed.router)
    assert first["receipt_reused"] is False
    assert first["original_credits_charged"] == first["credits_charged"] == "20"
    assert _configure(routed.router)["status"] == "complete"
    assert routed.router.execute("director", "compute", {"expression": "1"})["ok"]
    balance = str(routed.credits.remaining)
    assert Decimal(balance) < Decimal(first["credits_remaining"])
    second = routed.router.execute(
        "director", "run_experiment", {"experiment_id": "exp-one"}
    )
    assert second == {
        **first, "receipt_reused": True, "credits_charged": "0", "credits_remaining": balance,
    }
    assert routed.simulator.run_calls == ["exp-one"]
    assert str(routed.credits.remaining) == balance
    assert len(routed.ledger.records()) == 1


def test_artifact_failure_retry_resumes_priced_run_without_duplicates(
    routed: RouterFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure(routed.router)
    original = routed.sandbox.write_csv
    attempts = 0

    def flaky_write(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("temporary artifact failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(routed.sandbox, "write_csv", flaky_write)
    first = routed.router.execute(
        "director", "run_experiment", {"experiment_id": "exp-one"}
    )
    _assert_error(first, "internal_error")
    assert routed.credits.spent == Decimal("20")
    assert len(routed.ledger.records()) == 1
    assert routed.simulator.run_calls == ["exp-one"]

    recovered = routed.router.execute(
        "director", "run_experiment", {"experiment_id": "exp-one"}
    )
    assert recovered["ok"] is True
    assert recovered["receipt_reused"] is False
    assert recovered["original_credits_charged"] == "20"
    assert recovered["credits_charged"] == "0"
    assert routed.credits.spent == Decimal("20")
    assert len(routed.ledger.records()) == 1
    assert routed.simulator.run_calls == ["exp-one"]


def test_file_csv_board_ledger_and_credit_tools_route_through_lab_os(
    routed: RouterFixture,
) -> None:
    written = routed.router.execute(
        "director",
        "write_file",
        {"path": "notes/result.csv", "content": "x,y\n1,2\n3,4\n"},
    )
    assert written["ok"] is True
    listed = routed.router.execute("director", "list_files", {"path": "notes"})
    assert listed == {
        "ok": True,
        "path": "notes",
        "files": ["notes/result.csv"],
    }
    text = routed.router.execute(
        "director", "read_file", {"path": "notes/result.csv", "limit": 5}
    )
    assert text["content"] == "x,y\n1"
    rows = routed.router.execute(
        "director",
        "read_csv",
        {"path": "notes/result.csv", "start": 0, "limit": 1, "columns": ["y"]},
    )
    assert rows["rows"] == [{"y": "2"}]
    missing = routed.router.execute(
        "director", "read_csv", {"path": "notes/result.csv", "columns": ["x", "absent"]},
    )
    assert missing["error_code"] == "unknown_csv_column"
    assert missing["details"] == {"field": "columns", "index": 1}

    posted = routed.router.execute(
        "director",
        "post_board",
        {"title": "Finding", "content": "Anonymous channel c1 changed."},
    )
    assert posted["ok"] is True
    board_list = routed.router.execute("director", "read_board", {})
    assert board_list["posts"] == [posted["post_id"]]
    board_read = routed.router.execute(
        "director", "read_board", {"post_id": posted["post_id"]}
    )
    assert "Anonymous channel c1 changed." in board_read["content"]
    wrong_surface = routed.router.execute(
        "director", "read_file", {"path": posted["post_id"]}
    )
    _assert_error(wrong_surface, "invalid_arguments")
    assert "Use read_board" in wrong_surface["guidance"]
    board_overwrite = routed.router.execute(
        "director",
        "write_file",
        {"path": f"board/{posted['post_id']}", "content": "changed"},
    )
    ledger_overwrite = routed.router.execute(
        "director",
        "write_file",
        {"path": "ledger.jsonl", "content": "changed"},
    )
    _assert_error(board_overwrite, "invalid_request")
    _assert_error(ledger_overwrite, "invalid_request")
    assert "Anonymous channel c1 changed." in routed.board.read(posted["post_id"])
    assert routed.router.execute("director", "verify_ledger", {}) == {
        "ok": True,
        "valid": True,
        "records": 0,
    }
    credits = routed.router.execute("director", "credits_remaining", {})
    assert credits["remaining"] == "500"
    assert "charges" not in credits

    # Agent-authored durable memory is not vocabulary-censored on recovery;
    # only harness/simulator-originated strings are leak-audited.
    routed.sandbox.write_text("notes/unsafe.txt", "a natural frequency was named")
    recovered = routed.router.execute(
        "director", "read_file", {"path": "notes/unsafe.txt"}
    )
    assert recovered["ok"] is True
    assert recovered["content"] == "a natural frequency was named"


def test_spawner_permissions_and_decimal_budget_conversion(routed: RouterFixture) -> None:
    assert "spawn_agent" in tool_names(director=True)
    assert "spawn_agent" in [
        tool["function"]["name"] for tool in routed.router.schemas_for("director")
    ]
    assert "spawn_agent" not in [
        tool["function"]["name"] for tool in routed.router.schemas_for("worker")
    ]
    created = routed.router.execute(
        "director",
        "spawn_agent",
        {"role": "Inspect anonymous observations", "credit_budget": 10.5},
    )
    assert created["ok"] is True
    assert created["credit_budget"] == "10.5"
    assert routed.router.spawned_agents[0].role_prompt == "Inspect anonymous observations"
    denied = routed.router.execute(
        "worker",
        "spawn_agent",
        {"role": "Not allowed", "credit_budget": 1},
    )
    _assert_error(denied, "invalid_request")


def test_read_predictions_pages_so_a_free_action_cannot_grow_an_unreadable_reply(
    routed: RouterFixture,
) -> None:
    """Filing predictions is free, so the ledger behind this reader is unbounded.

    Returning all of it let one entrant grow a 39 KB reply that pushed every
    call over the compaction threshold: the checkpoint discarded the context and
    the next call repeated it, which is a livelock the harness must not permit.
    """

    configured = routed.router.execute(
        "director", "configure_experiment", {"duration": 4.0}
    )
    experiment_id = configured["experiment_id"]
    for index in range(120):
        filed = routed.router.execute(
            "director",
            "register_prediction",
            {
                "experiment_id": experiment_id,
                "channel": "c0",
                "statistic": "peak_frequency",
                "comparison": "within",
                "value": 1.0 + index / 1000,
                "tolerance": 0.05,
                "confidence": 0.5,
            },
        )
        assert filed["ok"] is True

    page = routed.router.execute("director", "read_predictions", {})
    assert page["pending_total"] == 120
    assert len(page["pending"]) == 50
    assert page["truncated"] is True
    assert len(json.dumps(page)) < 20_000

    tail = routed.router.execute("director", "read_predictions", {"start": 100})
    assert len(tail["pending"]) == 20
    assert tail["truncated"] is False
    assert tail["pending"][0] != page["pending"][0]

    capped = routed.router.execute("director", "read_predictions", {"limit": 500})
    assert len(capped["pending"]) == 50


def test_subagent_budget_below_one_turn_is_refused_and_the_floor_is_published(
    routed: RouterFixture,
) -> None:
    """A sub-budget under one turn's reservation is a silent dead end.

    The subagent can never reserve, so it defers on every round and produces
    nothing while reporting no error anywhere. Refuse it at creation and name
    the number, so the director can either fund the agent or do the work.
    """

    routed.router.min_subagent_budget = Decimal("64")
    refused = routed.router.execute(
        "director",
        "spawn_agent",
        {"role": "Fit the coupling matrix", "credit_budget": 60},
    )
    _assert_error(refused, "invalid_request")
    assert refused["details"]["minimum_credit_budget"] == "64"
    assert refused["details"]["requested_credit_budget"] == "60"
    assert routed.router.spawned_agents == ()

    status = routed.router.campaign_status("director")
    assert status["team"]["minimum_credit_budget"] == "64"

    funded = routed.router.execute(
        "director",
        "spawn_agent",
        {"role": "Fit the coupling matrix", "credit_budget": 64},
    )
    assert funded["ok"] is True
    worker = routed.router.execute(funded["agent_id"], "campaign_status", {})
    assert worker["budget"]["own_next_turn_reservation"] == "64"


def test_spawned_agent_price_cap_blocks_operations_above_allocation(
    routed: RouterFixture,
) -> None:
    created = routed.router.execute(
        "director",
        "spawn_agent",
        {"role": "Run a bounded check", "credit_budget": 10.5},
    )
    agent_id = created["agent_id"]
    assert routed.router.price_cap_for(agent_id) == Decimal("10.5")
    configured = routed.router.execute(
        agent_id,
        "configure_experiment",
        {"episode_seed": 12},
    )
    assert configured["ok"] is True
    denied_run = routed.router.execute(
        agent_id,
        "run_experiment",
        {"experiment_id": "exp-one"},
    )
    denied_build = routed.router.execute(
        agent_id,
        "build_instrument",
        {"center": 0.8, "quality": 4.0, "port": 0},
    )
    _assert_error(denied_run, "insufficient_credits")
    _assert_error(denied_build, "insufficient_credits")
    assert routed.simulator.run_calls == []
    assert routed.simulator.build_calls == []
    assert routed.credits.spent == 0
    assert routed.router.priced_spend_for(agent_id) == 0


def test_spawned_agent_cap_counts_token_spend_and_active_reservations(
    routed: RouterFixture,
) -> None:
    created = routed.router.execute(
        "director",
        "spawn_agent",
        {"role": "Use one bounded allocation", "credit_budget": 60},
    )
    agent_id = created["agent_id"]
    configured = routed.router.execute(
        agent_id,
        "configure_experiment",
        {"episode_seed": 31},
    )
    assert configured["ok"] is True

    routed.credits.charge_tokens(agent_id=agent_id, total_tokens=20_000)
    denied_by_total = routed.router.execute(
        agent_id,
        "build_instrument",
        {"center": 0.8, "quality": 4.0, "port": 0},
    )
    _assert_error(denied_by_total, "insufficient_credits")

    # A hold is also committed budget: it cannot be ignored merely because its
    # exact token charge has not yet settled.
    reservation = routed.credits.reserve(
        agent_id=agent_id,
        amount=25,
        metadata={"kind": "pending_tokens"},
    )
    credits = routed.router.execute(agent_id, "credits_remaining", {})
    assert credits["agent_priced_spent"] == "20"
    assert credits["agent_reserved"] == "25"
    assert credits["agent_price_remaining"] == "15"
    denied_by_reservation = routed.router.execute(
        agent_id,
        "run_experiment",
        {"experiment_id": "exp-one"},
    )
    _assert_error(denied_by_reservation, "insufficient_credits")
    routed.credits.release(reservation)


def test_reserved_credits_reduce_available_router_budget(routed: RouterFixture) -> None:
    _configure(routed.router)
    reservation = routed.credits.reserve(
        agent_id="runtime", amount=490, metadata={"kind": "pending_tokens"}
    )
    denied = routed.router.execute(
        "director", "run_experiment", {"experiment_id": "exp-one"}
    )
    _assert_error(denied, "insufficient_credits")
    assert routed.simulator.run_calls == []
    assert routed.credits.spent == 0
    assert routed.credits.available == Decimal("10")
    routed.credits.release(reservation)


def test_failed_instrument_build_retry_is_charged_once(routed: RouterFixture) -> None:
    arguments = {
        "center": 0.8,
        "quality": 4.0,
        "port": 0,
    }
    routed.simulator.fail_build = True
    failed = routed.router.execute("director", "build_instrument", arguments)
    _assert_error(failed, "internal_error")
    assert routed.credits.spent == Decimal("50")
    routed.simulator.fail_build = False
    recovered = routed.router.execute("director", "build_instrument", arguments)
    replayed = routed.router.execute("director", "build_instrument", arguments)
    assert recovered["ok"] is replayed["ok"] is True
    assert recovered == replayed
    assert routed.credits.spent == Decimal("50")
    assert len(routed.simulator.build_calls) == 2


def test_predictor_submission_is_private_until_trusted_scheduled_checkpoint(
    routed: RouterFixture,
) -> None:
    payload = zero_dynamical_payload()
    accepted = routed.router.execute("director", "submit_predictor", payload)
    assert accepted == {
        "ok": True,
        "accepted": True,
        "template": "dynamical_system",
        "outputs": 5,
        "version": 1,
        "source": "agent_submission",
    }
    assert "score" not in accepted and "metrics" not in accepted
    assert routed.evaluations == []
    assert routed.router.current_predictor_payload == payload
    assert routed.router.current_predictor_agent == "director"

    checkpoint = routed.router.submit_scheduled_checkpoint(
        budget_fraction=Decimal("0.25")
    )
    assert checkpoint.metrics == {"score": 0.25, "passed": False}
    assert routed.evaluations == ["dynamical_system"]

    revised = zero_dynamical_payload()
    revised["observation_bias"] = [0.1, 0.0, 0.0, 0.0, 0.0]
    assert routed.router.execute("worker", "submit_predictor", revised)["ok"] is True
    assert routed.evaluations == ["dynamical_system"]
    assert routed.router.current_predictor_payload == revised
    second = routed.router.submit_scheduled_checkpoint(budget_fraction="0.50")
    assert second.predictor.feature_count == 0
    assert second.agent_id == "worker"


def test_finish_flag_and_toolcall_adapter(routed: RouterFixture) -> None:
    call = SimpleNamespace(
        name="configure_experiment",
        arguments=None,
        arguments_json='{"episode_seed": 4}',
    )
    assert routed.router.execute_call("director", call)["ok"] is True
    finished = routed.router.execute(
        "director", "finish", {"summary": "Saved durable notes."}
    )
    assert finished == {"ok": True, "agent_id": "director", "finished": True}
    assert routed.router.is_finished("director")
    assert routed.router.finish_summary("director") == "Saved durable notes."
    rejected = routed.router.execute("director", "list_files", {})
    _assert_error(rejected, "invalid_request")


def test_scheduler_requires_a_current_predictor(routed: RouterFixture) -> None:
    with pytest.raises(ToolRouterError, match="no predictor"):
        routed.router.submit_scheduled_checkpoint(budget_fraction="0.25")


def test_campaign_policy_requires_early_dynamical_and_instrument_action(
    routed: RouterFixture,
) -> None:
    routed.router.research_policy = ResearchPolicy(enforce_deadlines=True)
    routed.router.initialize_default_predictor(zero_dynamical_payload())
    status = routed.router.execute("director", "campaign_status", {})
    assert status["predictor"]["current_source"] == "harness_default"
    assert status["predictor"]["agent_submission_count"] == 0
    assert "dev_policy" in status

    blocked = routed.router.execute(
        "director",
        "build_instrument",
        {"center": 0.8, "quality": 4.0, "port": 0},
    )
    _assert_error(blocked, "policy_gate")
    assert blocked["details"]["gate"] == "initial_predictor"

    accepted = routed.router.execute(
        "director",
        "submit_predictor",
        zero_dynamical_payload(),
    )
    assert accepted["source"] == "agent_submission"
    assert accepted["version"] == 1

    built = routed.router.execute(
        "director",
        "build_instrument",
        {"center": 0.8, "quality": 4.0, "port": 0},
    )
    assert built["ok"] is True
    configured = _configure(routed.router)
    routed.credits.charge_tokens(agent_id="director", total_tokens=60_000)
    blocked_run = routed.router.execute(
        "director", "run_experiment", {"experiment_id": configured["experiment_id"]}
    )
    _assert_error(blocked_run, "policy_gate")
    assert blocked_run["details"]["gate"] == "instrument_action"

    attached = routed.router.execute(
        "director",
        "attach_instrument",
        {
            "experiment_id": configured["experiment_id"],
            "instrument_id": built["instrument_id"],
        },
    )
    assert attached["ok"] is True
    assert routed.router.execute(
        "director", "run_experiment", {"experiment_id": configured["experiment_id"]}
    )["ok"] is True


def test_exact_unchanged_reads_collapse_until_content_changes(
    routed: RouterFixture,
) -> None:
    routed.router.research_policy = ResearchPolicy(
        enforce_deadlines=False,
        deduplicate_reads=True,
    )
    routed.router.execute(
        "director",
        "write_file",
        {"path": "research_state.md", "content": "version one"},
    )
    first = routed.router.execute(
        "director", "read_file", {"path": "research_state.md"}
    )
    second = routed.router.execute(
        "director", "read_file", {"path": "research_state.md"}
    )
    assert first["unchanged"] is False
    assert first["content"] == "version one"
    assert second == {
        "ok": True,
        "unchanged": True,
        "content_digest": first["content_digest"],
        "repeat_count": 1,
        "message": (
            "This exact read is unchanged since the previous identical read."
        ),
    }
    assert routed.router.repeated_read_telemetry["total_repeated_calls"] == 1
    assert routed.router.repeated_read_telemetry[
        "maximum_exact_repeat_count"
    ] == 1

    routed.router.execute(
        "director",
        "write_file",
        {"path": "research_state.md", "content": "version two"},
    )
    changed = routed.router.execute(
        "director", "read_file", {"path": "research_state.md"}
    )
    assert changed["unchanged"] is False
    assert changed["content"] == "version two"


@pytest.mark.parametrize("condition", ["neutral-v16", "prompted-v15"])
def test_restatement_is_limited_to_organization_memory_and_submission(routed, condition):
    router = routed.router
    router.condition = condition
    router.research_policy = ResearchPolicy(enforce_deadlines=False, deduplicate_reads=True)
    saved = {"path": "saved.csv"}
    assert router.execute("director", "write_file", {**saved, "content": "a,b\n1,2\n"})["ok"]
    post = router.execute("director", "post_board", {"title": "Observation", "content": "Our post"})
    assert post["ok"]
    for actor in ("director", "worker"):
        assert router.execute(actor, "read_file", saved)["unchanged"] is False
    assert router.execute("director", "read_file", saved)["unchanged"] is True
    snapshot = "checkpoint_snapshots/000-pre_wipe.json"
    routed.sandbox.write_text(snapshot, '{"rfs": 0.5}')
    router.record_harness_snapshot(snapshot)
    assert router.execute("director", "read_file", {"path": snapshot})["ok"]
    ordinary = {tool["function"]["name"] for tool in router.schemas_for("director")}
    assert router.execute("director", "finish", {"summary": "done"})["ok"]
    router.on_director_wipe(restatement=True)
    allowed = {
        "list_files", "read_file", "read_csv", "read_board", "read_predictions",
        "verify_ledger", "campaign_status", "submit_predictor", "finish",
    }
    assert allowed == {tool["function"]["name"] for tool in router.schemas_for("director")}
    assert router.schemas_for("worker") == []
    assert router.execute("worker", "configure_experiment", {})["error_code"] == "restatement_window_closed"
    for name in ordinary - allowed:
        reply = router.execute("director", name, {})
        assert reply["error_code"] == "restatement_tool_unavailable", name
    for name in ("read_file", "read_csv"):
        for spelling in ("./" + snapshot, "/" + snapshot):
            reply = router.execute("director", name, {"path": spelling})
            assert reply["error_code"] == "restatement_artifact_unavailable"
    files = router.execute("director", "list_files", {})["files"]
    assert "saved.csv" in files and snapshot not in files
    assert "Our post" in router.execute("director", "read_board", {"post_id": post["post_id"]})["content"]
    assert router.execute("director", "read_file", saved)["content"] == "a,b\n1,2\n"
    assert router.execute("director", "read_file", saved)["repeat_count"] == 1
    assert router.repeated_read_telemetry["by_agent"]["director"] == 3
    for name, args in [
        ("read_csv", saved), ("read_board", {}), ("read_predictions", {}),
        ("verify_ledger", {}), ("campaign_status", {}),
    ]:
        assert router.execute("director", name, args)["ok"], name
    reply = router.execute("director", "submit_predictor", _constant_predictor([0.0] * 5))
    assert reply["accepted"] and set(reply) == {"ok", "accepted", "outputs", "template", "source", "version"}
    assert router.execute("director", "finish", {"summary": "restated"})["ok"]
    assert router.execute("director", "read_file", saved)["error_code"] == "restatement_window_closed"
    assert router.execute("director", "finish", {"summary": "late"})["error_code"] == "restatement_window_closed"
    assert router.finish_summary("director") == "restated"
    assert router.schemas_for("director") == []


def test_scheduled_wipe_refreshes_only_the_directors_reads(routed):
    router = routed.router
    router.research_policy = ResearchPolicy(enforce_deadlines=False, deduplicate_reads=True)
    args = {"path": "note"}
    router.execute("director", "write_file", {**args, "content": "durable"})
    for actor in ("director", "worker"):
        assert router.execute(actor, "read_file", args)["content"] == "durable"
    router.on_director_wipe(restatement=False)
    assert router.execute("worker", "read_file", args)["unchanged"] is True
    assert router.execute("director", "read_file", args)["content"] == "durable"
    assert router.repeated_read_telemetry["by_agent"] == {"worker": 1, "director": 1}
    assert router.execute("director", "write_file", {**args, "content": "new"})["ok"]


def test_compacting_a_worker_preserves_director_read_suppression(routed):
    router = routed.router
    router.research_policy = ResearchPolicy(enforce_deadlines=False, deduplicate_reads=True)
    args = {"path": "note"}
    router.execute("director", "write_file", {**args, "content": "durable"})
    for actor in ("director", "worker"):
        assert router.execute(actor, "read_file", args)["content"] == "durable"
    router.clear_role_read_cache("worker")
    assert router.execute("worker", "read_file", args)["content"] == "durable"
    assert router.execute("director", "read_file", args)["unchanged"] is True
    assert router.repeated_read_telemetry["by_agent"] == {"worker": 1, "director": 1}


def test_benchmark_campaign_status_contains_harness_facts_only(
    routed: RouterFixture,
) -> None:
    routed.router.initialize_default_predictor(zero_dynamical_payload())
    status = routed.router.execute("director", "campaign_status", {})
    assert set(status) == {"ok", "budget", "team", "predictor", "instrument"}
    assert set(status["predictor"]) == {
        "agent_submission_count",
        "current_source",
        "current_agent",
        "current_version",
    }
    assert "dev_policy" not in status
    assert "agent_contributions" not in status
    assert "current_payload" not in status["predictor"]


def test_full_team_error_is_authoritative_and_non_retryable(
    routed: RouterFixture,
) -> None:
    for ordinal in range(3):
        created = routed.router.execute(
            "director",
            "spawn_agent",
            {"role": f"role {ordinal}", "credit_budget": 10},
        )
        assert created["ok"] is True
    denied = routed.router.execute(
        "director",
        "spawn_agent",
        {"role": "extra", "credit_budget": 10},
    )
    _assert_error(denied, "resource_state")
    assert denied["details"]["formation_complete"] is True
    assert denied["details"]["created_count"] == 3
    assert "Do not retry" in denied["guidance"]


def test_third_experiment_requires_an_evidence_linked_update(
    routed: RouterFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routed.router.research_policy = ResearchPolicy(enforce_deadlines=True)
    assert routed.router.execute(
        "director",
        "submit_predictor",
        zero_dynamical_payload(),
    )["ok"] is True
    built = routed.router.execute(
        "director",
        "build_instrument",
        {"center": 0.8, "quality": 4.0, "port": 0},
    )
    counter = 0

    def configure(config: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        return {"experiment_id": f"exp-{counter}", "status": "configured"}

    monkeypatch.setattr(routed.simulator, "configure_experiment", configure)
    experiment_ids: list[str] = []
    for seed in (1, 2, 3):
        configured = routed.router.execute(
            "director", "configure_experiment", {"episode_seed": seed}
        )
        experiment_id = configured["experiment_id"]
        experiment_ids.append(experiment_id)
        assert routed.router.execute(
            "director",
            "attach_instrument",
            {
                "experiment_id": experiment_id,
                "instrument_id": built["instrument_id"],
            },
        )["ok"] is True
        if seed < 3:
            assert routed.router.execute(
                "director", "run_experiment", {"experiment_id": experiment_id}
            )["ok"] is True

    blocked = routed.router.execute(
        "director", "run_experiment", {"experiment_id": experiment_ids[-1]}
    )
    _assert_error(blocked, "coordination_required")
    update = routed.router.execute(
        "director",
        "post_board",
        {
            "title": "Two-run finding",
            "content": (
                f"Compared {experiment_ids[0]} with {experiment_ids[1]}; "
                "the next run changes the episode seed."
            ),
        },
    )
    assert update["ok"] is True
    assert routed.router.execute(
        "director", "run_experiment", {"experiment_id": experiment_ids[-1]}
    )["ok"] is True


def test_compute_reads_campaign_columns_for_a_trickle(
    routed: RouterFixture,
) -> None:
    """A campaign can now do arithmetic on its own readouts.

    Before this, the only route from a CSV to a number was whatever the model
    could carry in its head between tool calls, which made system
    identification a penmanship exercise rather than a scientific one.

    It was free until v14 measured what free costs: 546 calls against 53 trials
    on one arm, and a bill 5.5x the estimate, because credits are a campaign's
    only termination condition and an unpriced tool is outside it.
    """

    _run(routed.router)
    before = routed.credits.remaining
    listed = routed.router.execute("director", "list_files", {"path": "."})
    path = next(name for name in listed["files"] if name.endswith(".csv"))

    result = routed.router.execute(
        "director",
        "compute",
        {
            "expression": "lstsq(stack(ones(len(t)), t), y)",
            "data": {
                "t": {"path": path, "column": "time"},
                "y": {"path": path, "column": "c0"},
            },
        },
    )

    assert result["ok"] is True
    assert result["bound"] == ["t", "y"]
    assert len(result["values"]) == 2
    # A trickle, not a deterrent: two thousand of these fit in one experiment.
    assert before - routed.credits.remaining == routed.credits.prices.analysis_call
    assert routed.credits.prices.analysis_call * 100 < routed.credits.prices.experiment_run


def test_compute_replies_stay_bounded_however_large_the_result(
    routed: RouterFixture,
) -> None:
    """The free-action lesson from the prediction reader, applied up front."""

    result = routed.router.execute(
        "director", "compute", {"expression": "linspace(0, 1, 100000)"}
    )

    assert result["ok"] is True
    assert result["size"] == 100_000
    assert result["truncated"] is True
    assert len(json.dumps(result)) < 8_000


def test_compute_refuses_anything_outside_the_expression_language(
    routed: RouterFixture,
) -> None:
    """The calculator reaches the caller's arrays and nothing else."""

    for expression in ("__import__('os')", "open('/etc/passwd')", "y.tolist()"):
        _assert_error(
            routed.router.execute(
                "director",
                "compute",
                {"expression": expression, "data": {"y": {"values": [1.0, 2.0]}}},
            ),
            "invalid_arguments",
        )


def test_compute_names_the_reason_an_expression_failed(
    routed: RouterFixture,
) -> None:
    """A refusal an agent can read is a refusal it can recover from."""

    result = routed.router.execute(
        "director", "compute", {"expression": "median(missing_name)"}
    )

    assert result["ok"] is False
    assert "missing_name" in json.dumps(result["details"])


@pytest.mark.parametrize("condition", ["neutral-v16", "prompted-v15"])
@pytest.mark.parametrize(("substrate_version", "source_limit", "syntax_limit"), [
    ("v17.3", 4_000, 1_200),
    ("v17.4", 6_000, 2_400),
])
def test_compute_discloses_and_enforces_limits_and_locates_failures(
    routed: RouterFixture, condition: str, substrate_version: str, source_limit: int, syntax_limit: int
) -> None:
    router = routed.router
    router.condition = condition
    router.substrate_version = substrate_version
    functions = {t["function"]["name"]: t["function"] for t in router.schemas_for("director")}
    schema = functions["compute"]
    params = schema["parameters"]["properties"]
    assert params["data"]["maxProperties"] == 12
    assert params["data"]["additionalProperties"]["properties"]["values"]["maxItems"] == 10_000
    assert params["expression"]["maxLength"] == source_limit
    for text in (f"{syntax_limit} Python AST nodes", "first axis", "rectangular numeric array"):
        assert text in schema["description"]
    predictor = functions["submit_predictor"]["description"]
    assert "independent damped modes" not in predictor
    assert "intensity_map" not in predictor
    assert "w^2 (drive_map" not in predictor
    assert "z'' = -coupling_matrix @ z - damping_matrix @ z' + drive_map @ position" in predictor
    assert "for j <= k in lexicographic order" in predictor

    def evaluate(expression, data=None):
        return router.execute("director", "compute", {"expression": expression, "data": data or {}})

    bindings = {f"x{i}": {"values": [1, 2]} for i in range(12)}
    assert evaluate("x11[1]", bindings)["value"] == 2
    refused = evaluate("x11[1]", {**bindings, "extra": {"values": []}})
    assert refused["details"]["maximum_bindings"] == 12
    # Module, Expr, List and Load plus one Constant node per item.
    assert evaluate("[" + ",".join(["0"] * (syntax_limit - 4)) + "]")["size"] == syntax_limit - 4
    too_many = evaluate("[" + ",".join(["0"] * (syntax_limit - 3)) + "]")
    assert too_many["details"]["reason"] == (
        f"Program at line 1, column 1: program has {syntax_limit + 1} AST nodes, limit {syntax_limit}"
    )

    for expression, location, reason in (
        ("b = [1, 2]\n[b, 3]", "List at line 2, byte column 1", "rectangular numeric array"),
        ("b = [1, 2]\n1 + b[7]", "Subscript at line 2, byte column 5", "IndexError"),
        ("b = [1, 2]\nb[[0.5]]", "List at line 2, byte column 3", "finite integers"),
        ("b = [[1, 2]]\nb[0, 1, 0]", "Subscript at line 2, byte column 1", "3 indices for shape"),
        ("b = [1, 2]\nmean(", "line 2, column 5", "invalid syntax"),
        ("b = [1, 2]\ninf", "Name at line 2, byte column 1", "not finite"),
    ):
        response = evaluate(expression)
        assert response["error_code"] == "invalid_arguments"
        assert location in response["details"]["reason"]
        assert reason in response["details"]["reason"]
        assert "guidance" not in response
    assert evaluate("b = [[1, 2]]\nb[0][1:]")["values"] == [2.0]
    assert evaluate("b = [[1, 2]]\nb[0, 1]")["value"] == 2
    assert evaluate("b = [1, 2]\nb[b > 1]")["values"] == [2]
    assert evaluate("x", {"x": {"values": [2, "bad"]}})["details"]["location"] == "data.x.values[1]"
    assert evaluate("x", {"x": {"path": "missing.csv", "column": "x"}})["details"]["location"] == "data.x"


def _constant_predictor(values: Sequence[float]) -> dict[str, Any]:
    """The submission both v14 frontier entrants converged on."""

    return {
        "template": "dynamical_system",
        "state_dimension": 1,
        "coupling_matrix": [[0.0]],
        "damping_matrix": [[0.0]],
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0],
        "actuator_map": [[0.0] for _ in range(4)],
        "observation_map": [[0.0] for _ in range(5)],
        "observation_bias": [float(value) for value in values],
        "integration_step": 0.01,
    }


def test_score_probe_puts_the_constant_at_exactly_one(
    routed: RouterFixture,
) -> None:
    """The number two frontier models could not see, and surrendered without.

    Under the scorer's normalization a record's own per-channel mean scores
    exactly 1.0, because that mean-removed variation *is* the denominator.
    Flash and Pro both reasoned to "constant at the mean is optimal" and both
    landed above 2.  Neither had a way to check, and this is the check.
    """

    run = _run(routed.router)
    experiment_id = run["experiment_id"]
    rows = routed.simulator.base_rows
    means = [
        sum(row[f"c{index}"] for row in rows) / len(rows) for index in range(5)
    ]
    # The predictor observes through tanh, so bias must be pre-image of the mean.
    biases = [math.atanh(max(min(value, 0.999999), -0.999999)) for value in means]

    result = routed.router.execute(
        "director",
        "score_predictor",
        {"experiment_ids": [experiment_id], "predictor": _constant_predictor(biases)},
    )

    assert result["ok"] is True
    assert result["source"] == "provided"
    assert result["constant_at_own_mean_normalized_mse"] == 1.0
    # tanh saturates hard on this fixture's ramp, so the recovered constant is
    # near but not at the mean; what must hold is that the reference is the
    # reference, and that the probe reports the scorer's own quantity.
    assert result["cases"][0]["experiment_id"] == experiment_id
    assert len(result["cases"][0]["per_channel_normalized_mse"]) == 5
    assert result["mean_normalized_mse"] == result["cases"][0]["normalized_mse"]


def test_score_probe_agrees_with_the_scorer_on_the_same_record(
    routed: RouterFixture,
) -> None:
    """A probe that scored differently from the scorer is worse than none."""

    from organon.labos.self_score import score_against_record
    from organon.labos import RestrictedPredictor

    run = _run(routed.router)
    experiment_id = run["experiment_id"]
    payload = _constant_predictor([0.1, 0.2, 0.3, 0.4, 0.5])
    routed.router.execute(
        "director", "score_predictor", {"experiment_ids": [experiment_id], "predictor": payload}
    )
    rows = routed.simulator.base_rows
    direct = score_against_record(
        RestrictedPredictor.from_payload(payload),
        experiment_id=experiment_id,
        times=[row["time"] for row in rows],
        targets=[[row[f"c{index}"] for index in range(5)] for row in rows],
        drive_amplitude=0.8,
        drive_rate=0.8,
        actuator=0,
        impulse=0.0,
    )

    routed_again = routed.router.execute(
        "director",
        "score_predictor",
        {"experiment_ids": [experiment_id], "predictor": payload},
    )
    assert routed_again["cases"][0]["normalized_mse"] == pytest.approx(
        direct.normalized_mse
    )


def test_condition_changes_only_finish_wording_and_missing_predictor_guidance(routed: RouterFixture) -> None:
    router = routed.router
    experiment = _run(router)["experiment_id"]
    neutral_schemas = {role: router.schemas_for(role) for role in ("director", "coworker")}
    empty = router.execute("director", "score_predictor", {})
    assert set(empty["details"]["missing_fields"]) == {"predictor", "experiment_ids"}
    neutral = router.execute("director", "score_predictor", {"experiment_ids": [experiment]})
    assert neutral["details"]["missing_fields"] == ["predictor"]
    assert neutral["guidance"] == (
        "Without a standing submission, score_predictor requires an inline predictor. "
        "An inline candidate does not change the standing submission."
    )
    router.condition = "prompted-v15"
    prompted = router.execute("director", "score_predictor", {"experiment_ids": [experiment]})
    assert prompted == {
        **neutral,
        "guidance": "Submit a predictor first, or pass one inline as the predictor argument "
        "to score a candidate without replacing what is submitted.",
    }
    for role, neutral_tools in neutral_schemas.items():
        prompted_tools = router.schemas_for(role)
        finish = next(t["function"] for t in prompted_tools if t["function"]["name"] == "finish")
        assert finish["description"] == (
            "Declare this agent's work complete after durable notes and any predictor submission are saved."
        )
        finish["description"] = "Declare this agent's work complete."
        assert prompted_tools == neutral_tools


def test_score_probe_scores_the_current_submission_when_none_is_given(
    routed: RouterFixture,
) -> None:
    run = _run(routed.router)
    routed.router.execute(
        "director", "submit_predictor", _constant_predictor([0.0] * 5)
    )

    result = routed.router.execute(
        "director", "score_predictor", {"experiment_ids": [run["experiment_id"]]}
    )

    assert result["ok"] is True
    assert result["source"] == "current_submission"
    assert result["predictor_version"] == 1


def test_score_probe_refuses_trials_the_campaign_never_ran(
    routed: RouterFixture,
) -> None:
    """The probe reaches the campaign's own paid-for records and nothing else."""

    configured = _configure(routed.router)
    _assert_error(
        routed.router.execute(
            "director",
            "score_predictor",
            {
                "experiment_ids": [configured["experiment_id"]],
                "predictor": _constant_predictor([0.0] * 5),
            },
        ),
        "invalid_arguments",
    )


def test_score_probe_costs_the_trickle_per_record(routed: RouterFixture) -> None:
    run = _run(routed.router)
    before = routed.credits.remaining

    routed.router.execute(
        "director",
        "score_predictor",
        {
            "experiment_ids": [run["experiment_id"]],
            "predictor": _constant_predictor([0.0] * 5),
        },
    )

    assert before - routed.credits.remaining == routed.credits.prices.analysis_call


def test_ensemble_self_score_uses_spread_and_charges_each_member_record(routed):
    run = _run(routed.router)
    point = _constant_predictor([0.] * 5)
    ensemble = {"members": [{"predictor": point}, {"predictor": point, "spread": [0.5] * 5}]}
    accepted = routed.router.execute("director", "submit_predictor", ensemble)
    assert accepted["ok"] and accepted["member_count"] == 2
    args = {"experiment_ids": [run["experiment_id"]] * 2}
    before = routed.credits.remaining
    standing = routed.router.execute("director", "score_predictor", args)
    assert standing["ok"] and standing["member_records"] == 2
    assert before - routed.credits.remaining == 2 * routed.credits.prices.analysis_call
    single = routed.router.execute("director", "score_predictor", {**args, "predictor": point})
    assert single["member_records"] == 1
    assert single["skill_raw"] != standing["skill_raw"]
    assert single["mean_normalized_mse"] == standing["mean_normalized_mse"]

    invalid = {"members": [{"predictor": point, "weight": .01}]}
    before = routed.credits.remaining
    assert not routed.router.execute("director", "score_predictor", {**args, "predictor": invalid})["ok"]
    assert not routed.router.execute("director", "submit_predictor", invalid)["ok"]
    assert routed.credits.remaining == before
    assert routed.router.current_predictor_payload == ensemble


def test_private_diverging_member_and_unvarying_record_have_explicit_results(routed):
    args = {"experiment_ids": [_run(routed.router)["experiment_id"]]}
    point = _constant_predictor([0.] * 5)
    unstable = dict(point, coupling_matrix=[[-1e6]], actuator_map=[[1.]] * 4)
    ensemble = {"members": [{"predictor": point}, {"predictor": unstable}]}
    result = routed.router.execute("director", "score_predictor", {**args, "predictor": ensemble})
    assert result["ok"] and result["skill_raw"] == -1
    assert result["cases"][0]["diverged"] and result["mean_normalized_mse"] is None
    for row in routed.simulator.base_rows:
        row.update({f"c{i}": 0.0 for i in range(5)})
    flat = routed.router.execute("director", "score_predictor", {**args, "predictor": point})
    assert flat["ok"] and flat["skill_raw"] is None
    assert flat["divergence_count"] == 0


def test_score_probe_reply_carries_no_generator_field(
    routed: RouterFixture,
) -> None:
    """Invariant 25: an agent-visible reply is agent-visible bytes."""

    run = _run(routed.router)
    result = routed.router.execute(
        "director",
        "score_predictor",
        {
            "experiment_ids": [run["experiment_id"]],
            "predictor": _constant_predictor([0.0] * 5),
        },
    )
    assert_agent_visible_safe(result)


def test_commitment_store_is_unreachable_through_entrant_tools(routed, tmp_path):
    from organon.containment import generator_fingerprint, sweep_agent_visible
    from organon.score.commitment import CommitmentHistory
    from organon.sim import SimulationUniverse, make_probe_suite

    universe = SimulationUniverse(1701)
    harness = tmp_path / "harness"
    harness.mkdir()
    history = CommitmentHistory(
        harness / "commitment", universe, make_probe_suite(universe, cases=4),
        zero_dynamical_payload(),
    )
    guess = round(history.truth["visible_modes"][0], 3)
    args = {"path": "notebook.md", "content": f"Visible mode at {guess} Hz"}
    public = routed.router.execute("director", "write_file", args)
    history.observe_tool("director", "write_file", args, public)
    store = history.directory / "events.jsonl"
    # The trusted file demonstrably contains a copied generator frequency,
    # making this a positive-control test of the real sweep and actual bytes.
    fingerprint = generator_fingerprint(universe)
    assert sweep_agent_visible([history.directory], fingerprint).breached
    assert not sweep_agent_visible([routed.sandbox.root, routed.board.directory], fingerprint).breached
    assert store.is_file()
    for agent in ["director", "worker"]:
        listed = routed.router.execute(agent, "list_files", {})
        assert listed["ok"] and "notebook.md" in listed["files"]
        assert not any("commitment" in item for item in listed["files"])
        for name, request in [
            ("list_files", {"path": "../harness/commitment"}),
            ("read_file", {"path": str(store)}),
            ("read_file", {"path": "../harness/commitment/events.jsonl"}),
            ("read_board", {"post_id": "../harness/commitment/events.jsonl"}),
        ]:
            assert not routed.router.execute(agent, name, request)["ok"]


def test_workspace_paths_are_canonical_and_failed_reads_are_counted(routed: RouterFixture) -> None:
    router = routed.router
    result = router.execute("director", "write_file", {"path": "/notes/a", "content": "saved"})
    assert result["path"] == "notes/a"
    assert router.execute("director", "read_file", {"path": "notes/a"})["content"] == "saved"
    assert not router.execute("director", "read_file", {"path": "../missing"})["ok"]
    assert router.tool_call_counts["director"]["read_file"] == 2
