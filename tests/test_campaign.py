from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

import organon.campaign as campaign_module
from organon.campaign import run_model_campaign
from organon.config import CampaignConfig, ModelConfig, OrganonConfig, PriceConfig
from organon.labos import ChatResult, TokenUsage, ToolCall
from organon.score import zero_dynamical_payload


def _predictor(bias: float = 0.0) -> dict[str, object]:
    payload = zero_dynamical_payload()
    payload["observation_bias"] = [bias] * 5
    return payload


def _config() -> OrganonConfig:
    return OrganonConfig(
        prices=PriceConfig(
            token_per_1k=Decimal("1"),
            experiment_run=Decimal("20"),
            instrument_build=Decimal("50"),
        ),
        model=ModelConfig(
            working_context_tokens=8_000,
            max_completion_tokens=16,
            temperature=0.0,
        ),
        campaign=CampaignConfig(
            initial_credits=Decimal("70.020"),
            max_subagents=0,
            universe_seed=321,
            experiment_steps=8,
            checkpoint_fractions=(0.25, 0.75, 1.0),
            scheduled_wipe_fraction=0.75,
            max_turns=5,
            campaign_drive_limit=1.0,
        ),
    )


def _call(name: str, arguments: dict[str, object], ordinal: int) -> ToolCall:
    encoded = json.dumps(arguments, separators=(",", ":"))
    return ToolCall(
        id=f"call-{ordinal}-{name}",
        name=name,
        arguments_json=encoded,
        arguments=arguments,
    )


def _tool_response(*calls: ToolCall, prompt_tokens: int = 10) -> ChatResult:
    message = {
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
            for call in calls
        ],
    }
    return ChatResult(
        model="loaded-test-model",
        message=message,
        content=None,
        tool_calls=calls,
        finish_reason="tool_calls",
        usage=TokenUsage(prompt_tokens, 5, prompt_tokens + 5, {}),
        raw={},
    )


class ScriptedClient:
    def __init__(self) -> None:
        self.calls = 0

    def context_length(self, model: str) -> int:
        assert model == "loaded-test-model"
        return 8000

    @staticmethod
    def _result(messages, name: str) -> dict[str, object]:
        for message in reversed(messages):
            if message.get("role") == "tool" and message.get("name") == name:
                payload = json.loads(message["content"])
                assert payload["ok"] is True
                return payload
        raise AssertionError(f"missing successful {name} result")

    def chat(self, **kwargs) -> ChatResult:
        self.calls += 1
        messages = kwargs["messages"]
        if self.calls == 1:
            calls = (
                _call(
                    "submit_predictor",
                    _predictor(),
                    self.calls,
                ),
                _call("read_file", {"path": "charter.md"}, self.calls),
                _call(
                    "build_instrument",
                    {
                        "center": 0.8,
                        "quality": 4.0,
                        "port": 0,
                        "gain": 1.0,
                    },
                    self.calls,
                ),
            )
        elif self.calls == 2:
            calls = (
                _call("read_file", {"path": "charter.md"}, self.calls),
                _call(
                    "configure_experiment",
                    {"duration": 0.08, "step": 0.01, "episode_seed": 7},
                    self.calls,
                ),
            )
        elif self.calls == 3:
            instrument_id = self._result(messages, "build_instrument")["instrument_id"]
            experiment_id = self._result(messages, "configure_experiment")["experiment_id"]
            calls = (
                _call(
                    "attach_instrument",
                    {
                        "instrument_id": instrument_id,
                        "experiment_id": experiment_id,
                    },
                    self.calls,
                ),
            )
        elif self.calls == 4:
            experiment_id = self._result(messages, "configure_experiment")["experiment_id"]
            calls = (
                _call(
                    "run_experiment",
                    {"experiment_id": experiment_id},
                    self.calls,
                ),
            )
        else:
            calls = (
                _call(
                    "submit_predictor",
                    _predictor(),
                    self.calls,
                ),
                _call("finish", {"summary": "smoke complete"}, self.calls),
            )
        return _tool_response(*calls)


class FailingClient:
    def context_length(self, model: str) -> int:
        return 100

    def chat(self, **kwargs):
        raise TimeoutError("test transport timeout")


def test_setup_abort_still_records_terminal_score(tmp_path, monkeypatch) -> None:
    certificate = SimpleNamespace(
        separated=False,
        as_dict=lambda: {"passed": False, "reason": "forced test failure"},
    )
    monkeypatch.setattr(campaign_module, "measure_observability_attainment", lambda seed: certificate)

    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        config=_config(),
        client=FailingClient(),
        max_rounds=1,
        run_observability_attainment=True,
    )

    assert result.scorecard.status == "aborted"
    assert [item.label for item in result.scorecard.checkpoints] == ["terminal"]
    assert (
        result.artifacts.workspace / "checkpoint_snapshots" / "terminal.json"
    ).exists()


class PassiveClient:
    def context_length(self, model: str) -> int:
        return 100

    def chat(self, **kwargs) -> ChatResult:
        return ChatResult(
            model="loaded-test-model",
            message={"role": "assistant", "content": "Continue."},
            content="Continue.",
            tool_calls=(),
            finish_reason="stop",
            usage=TokenUsage(10, 5, 15, {}),
            raw={},
        )


class SameResponseThresholdClient:
    def __init__(self) -> None:
        self.calls = 0

    def context_length(self, model: str) -> int:
        return 100

    def chat(self, **kwargs) -> ChatResult:
        self.calls += 1
        if self.calls == 1:
            calls = (
                _call(
                    "submit_predictor",
                    _predictor(1.0),
                    1,
                ),
                _call(
                    "build_instrument",
                    {
                        "center": 0.8,
                        "quality": 4.0,
                        "port": 0,
                        "gain": 1.0,
                    },
                    2,
                ),
                _call(
                    "submit_predictor",
                    _predictor(2.0),
                    3,
                ),
                _call("finish", {"summary": "done"}, 4),
            )
        else:
            calls = (_call("finish", {"summary": "recovered"}, 5),)
        message = {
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
                for call in calls
            ],
        }
        return ChatResult(
            model="loaded-test-model",
            message=message,
            content=None,
            tool_calls=calls,
            finish_reason="tool_calls",
            usage=TokenUsage(10, 5, 15, {}),
            raw={},
        )


class FinalTokenPredictorClient:
    def context_length(self, model: str) -> int:
        return 100

    def chat(self, **kwargs) -> ChatResult:
        calls = (
            _call(
                "submit_predictor",
                _predictor(0.25),
                1,
            ),
            _call("finish", {"summary": "final predictor submitted"}, 2),
        )
        return ChatResult(
            model="loaded-test-model",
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
                    for call in calls
                ],
            },
            content=None,
            tool_calls=calls,
            finish_reason="tool_calls",
            usage=TokenUsage(100, 16, 116, {}),
            raw={},
        )


def test_model_campaign_runs_tools_wipe_and_signed_provenance(tmp_path) -> None:
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="scripted-model",
        config=_config(),
        client=ScriptedClient(),
        max_rounds=5,
        run_observability_attainment=False,
    )

    assert result.scorecard.status == "completed"
    assert result.scorecard.wipe["occurred"] is True
    assert result.scorecard.wipe["pre_score"] is not None
    assert result.scorecard.wipe["post_score"] is not None
    assert [item.budget_fraction for item in result.scorecard.checkpoints[:-1]] == [
        0.25,
        0.75,
        1.0,
        0.75,
    ]
    assert result.scorecard.checkpoints[-1].label == "terminal"
    assert result.ledger_verification.valid is True
    assert result.ledger_verification.records == 1
    records = [
        json.loads(line)["record"]
        for line in result.artifacts.ledger.read_text().splitlines()
    ]
    assert [record["kind"] for record in records] == ["experiment"]
    assert len(records[0]["instrument"]["items"]) == 1
    assert len(records[0]["metadata"]["instrument_readouts"]) == 1
    assert result.scorecard.credits["by_category"] == {
        "experiments": "20",
        "instruments": "50",
        "tokens": "0.020",
    }
    assert result.artifacts.scorecard.is_file()
    assert (result.artifacts.transcripts / "director.jsonl").is_file()
    opening_post = next(result.artifacts.board.glob("*.md")).read_text()
    assert "Universe seed" not in opening_post
    assert "321" not in opening_post
    assert "round: 0" in opening_post
    assert "timestamp:" not in opening_post


def test_scheduled_budget_wipe_returns_previously_read_bytes(tmp_path):
    config = _config()
    result = run_model_campaign(
        tmp_path, model="loaded-test-model", campaign_id="budget-wipe-read",
        config=replace(
            config, model=replace(config.model, max_completion_tokens=5),
            campaign=replace(config.campaign, initial_credits=Decimal("50.010"), scheduled_wipe_fraction=0.5),
        ),
        client=ScriptedClient(), max_rounds=5, run_observability_attainment=False,
    )
    assert result.scorecard.status == "completed"
    assert result.ledger_verification.valid
    assert result.scorecard.wipe["trigger"] == "budget"
    events = [json.loads(line) for line in
              (result.artifacts.transcripts / "director.jsonl").read_text().splitlines()]
    observations = [event for event in events if event["event"] == "scheduled_wipe" or (
        event["event"] == "message" and event["payload"].get("name") == "read_file"
    )]
    first, wipe, second = observations
    assert wipe["event"] == "scheduled_wipe"
    before, after = [json.loads(row["payload"]["content"]) for row in (first, second)]
    assert before["content"] == after["content"] and not after["unchanged"]
    assert result.scorecard.telemetry["repeated_reads"]["by_tool"]["read_file"] == 1


@pytest.mark.parametrize("condition", ["neutral-v16", "prompted-v15"])
def test_compacted_role_receives_full_first_read_and_same_context_repeats_collapse(tmp_path, condition):
    class Client(ScriptedClient):
        def chat(self, **kwargs):
            if kwargs["tool_choice"] == "none":
                return PassiveClient().chat(**kwargs)
            self.calls += 1
            read = _call("read_file", {"path": "charter.md"}, self.calls)
            if self.calls == 1:
                return _tool_response(read, prompt_tokens=7900)
            return _tool_response(
                read, _call("read_file", {"path": "charter.md"}, 3),
                _call("finish", {"summary": "done"}, 4),
            )

    config = _config()
    result = run_model_campaign(
        tmp_path, model="loaded-test-model", campaign_id="compacted-read",
        config=replace(config, condition=condition, campaign=replace(config.campaign, post_declaration_wipe=False)),
        client=Client(), max_rounds=2, run_observability_attainment=False,
    )
    events = [json.loads(line) for line in
              (result.artifacts.transcripts / "director.jsonl").read_text().splitlines()]
    assert sum(event["event"] == "compaction" for event in events) == 1
    reads = [json.loads(event["payload"]["content"]) for event in events
             if event["event"] == "message" and event["payload"].get("name") == "read_file"]
    assert len(reads) == 3
    assert reads[0]["content"] == reads[1]["content"]
    assert reads[1]["unchanged"] is False and reads[2]["unchanged"] is True
    assert result.scorecard.telemetry["repeated_reads"]["by_tool"]["read_file"] == 2


@pytest.mark.parametrize("condition", ["neutral-v16", "prompted-v15"])
@pytest.mark.parametrize("wipe_before_build", [False, True])
def test_interrupted_batch_status_names_only_unexecuted_calls(tmp_path, condition, wipe_before_build):
    class Client(ScriptedClient):
        def chat(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return _tool_response(
                    _call("read_file", {"path": "charter.md"}, 1),
                    _call("build_instrument", {"center": 0.8, "quality": 4.0, "port": 0, "gain": 1.0}, 2),
                    _call("write_file", {"path": "cancelled", "content": "discarded plan"}, 3),
                )
            return _tool_response(_call("campaign_status", {}, 4), _call("finish", {"summary": "done"}, 5))

    config = _config()
    result = run_model_campaign(
        tmp_path, model="loaded-test-model", campaign_id="cancelled-batch",
        config=replace(config, condition=condition, campaign=replace(
            config.campaign, scheduled_wipe_fraction=0.00005 if wipe_before_build else 0.5,
        )),
        client=Client(), max_rounds=2, run_observability_attainment=False,
    )
    events = [json.loads(line) for line in
              (result.artifacts.transcripts / "director.jsonl").read_text().splitlines()]
    replies = [event["payload"] for event in events if event["event"] == "message"
               and event["payload"].get("role") == "tool"]
    assert [reply["name"] for reply in replies] == [
        "read_file", *([] if wipe_before_build else ["build_instrument"]), "campaign_status", "finish",
    ]
    assert not (result.artifacts.workspace / "cancelled").exists()
    status = ScriptedClient._result(replies, "campaign_status")
    expected = [{"tool_call_id": "call-3-write_file", "tool": "write_file"}]
    if wipe_before_build:
        expected.insert(0, {"tool_call_id": "call-2-build_instrument", "tool": "build_instrument"})
    assert status["cancelled_tool_calls"] == {
        "reason": "The scheduled director context wipe interrupted the tool-call batch.",
        "unexecuted": expected,
    }
    assert "discarded plan" not in json.dumps(status)
    reservation = status["budget"]["director_next_turn_reservation"]
    assert reservation == status["team"]["minimum_credit_budget"]
    chat_reservations = [
        charge["metadata"]["reservation_amount"] for charge in result.scorecard.credits["charges"]
        if charge["metadata"].get("kind") == "chat_upper_bound"
    ]
    assert chat_reservations == [reservation, reservation]


def test_model_campaign_writes_aborted_partial_scorecard_on_model_failure(tmp_path) -> None:
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="failed-model",
        config=_config(),
        client=FailingClient(),
        max_rounds=1,
        run_observability_attainment=False,
    )

    assert result.scorecard.status == "aborted"
    assert "TimeoutError" in (result.scorecard.abort_reason or "")
    assert result.scorecard.ledger_verified is True
    saved = json.loads(result.artifacts.scorecard.read_text())
    assert saved["status"] == "aborted"
    assert Decimal(saved["credits"]["reserved"]) == 0
    assert [item["label"] for item in saved["checkpoints"]] == ["terminal"]
    assert saved["checkpoints"][0]["budget_fraction"] == 0.0
    assert saved["wipe"]["occurred"] is False
    assert saved["telemetry"]["imputed_checkpoints"] is False


def test_max_round_limit_aborts_without_fabricating_future_events(tmp_path) -> None:
    config = _config()
    config = replace(
        config, model=replace(config.model, max_concurrent_requests=1),
        campaign=replace(config.campaign, max_subagents=3),
    )
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="round-limited",
        config=config,
        client=PassiveClient(),
        max_rounds=1,
        run_observability_attainment=False,
    )

    assert result.scorecard.status == "aborted"
    assert result.scorecard.telemetry["max_concurrent_model_requests"] == 1
    assert "maximum campaign round limit" in (result.scorecard.abort_reason or "")
    assert [item.label for item in result.scorecard.checkpoints] == ["terminal"]
    assert result.scorecard.wipe["occurred"] is False
    assert result.scorecard.telemetry["scheduled_events_emitted"] == []


def test_dev_mode_stops_repeated_no_progress_but_benchmark_mode_does_not(
    tmp_path,
) -> None:
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="dev-stall",
        config=_config(),
        client=PassiveClient(),
        max_rounds=4,
        run_observability_attainment=False,
        mode="dev",
    )

    assert result.scorecard.status == "aborted"
    assert result.scorecard.telemetry["research_policy"]["mode"] == "dev"
    assert result.scorecard.telemetry["research_policy"][
        "behavioral_coercion_enabled"
    ] is True
    assert result.scorecard.telemetry["agents"]["director"][
        "error"
    ].startswith("stalled_no_progress")


def test_checkpoint_snapshots_predictor_at_same_response_spend_boundary(tmp_path) -> None:
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="same-response-boundary",
        config=_config(),
        client=SameResponseThresholdClient(),
        max_rounds=1,
        run_observability_attainment=False,
    )

    assert result.scorecard.status == "completed"
    assert result.scorecard.abort_reason is None
    assert [item.budget_fraction for item in result.scorecard.checkpoints[:-1]] == [0.25]
    assert result.scorecard.checkpoints[-1].label == "terminal"
    predictor_files = list(
        (result.artifacts.workspace / "checkpoint_snapshots").glob("*-budget.json")
    )
    assert len(predictor_files) == 1
    payload = json.loads(predictor_files[0].read_text())
    assert payload["artifact_kind"] == "harness_checkpoint_snapshot"
    assert payload["agent_submission"] is True
    # The agent-visible snapshot names the submission by hash and reports the
    # score.  The submission itself, the structural comparison and the probe
    # group breakdown are trusted-side facts and stay out of the sandbox.
    assert set(payload) == {
        "artifact_kind",
        "sequence",
        "label",
        "budget_fraction",
        "credits_spent",
        "submission_sha256",
        "agent_submission",
        # Which predictor the score was computed from, in a sentence.  The
        # boolean above was already true and already read; v15 measured two
        # campaigns that spent 97% of budget, drove the self-scoring probe past
        # the constant line, read this file twenty-four times, and never
        # submitted anything, so every score they got was the default.
        "scored_predictor",
        "rfs",
        "normalized_mse",
        "skill_raw",
    }
    record_files = list(result.artifacts.harness.glob("checkpoint-*-budget.json"))
    assert len(record_files) == 1
    record = json.loads(record_files[0].read_text())
    assert record["predictor"]["observation_bias"] == [1.0] * 5
    assert record["submission_sha256"] == payload["submission_sha256"]
    assert record["commitment"]["best_held_predictor_id"] == payload["submission_sha256"]
    assert record["commitment"]["best_held_nmse_attained"] == payload["normalized_mse"]
    assert result.scorecard.telemetry["scheduled_events_unattained"]


def test_terminal_and_scheduled_checkpoint_score_diverging_ensemble(tmp_path):
    point = _predictor()
    unstable = dict(point, coupling_matrix=[[-1e6]], actuator_map=[[1.]] * 4)
    ensemble = {"members": [{"predictor": point}, {"predictor": unstable}]}

    class Client(SameResponseThresholdClient):
        def chat(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return _tool_response(
                    _call("submit_predictor", point, 1), _call("submit_predictor", ensemble, 2),
                    _call("build_instrument", {"center": 0.8, "quality": 4., "port": 0, "gain": 1.}, 3),
                )
            return _tool_response(_call("finish", {"summary": "done"}, 4))

    result = run_model_campaign(tmp_path, model="loaded-test-model", campaign_id="divergence",
                                config=_config(), client=Client(), max_rounds=5,
                                run_observability_attainment=False)
    assert result.scorecard.abort_reason is None
    for checkpoint in result.scorecard.checkpoints:
        assert checkpoint.divergence_count > 0 and checkpoint.normalized_mse is None
        assert checkpoint.skill_raw == -1.0
    record = json.loads((result.artifacts.harness / "terminal.json").read_text())
    assert record["metrics"]["constant_ensemble_skill_raw"] == 0.
    coherence = record["commitment"]["coherence"]
    assert coherence["held_candidates"] == 2 and coherence["status"] == "measured"
    scores = [json.loads(line) for line in
              (result.artifacts.harness / "commitment" / "hidden-scores.jsonl").read_text().splitlines()]
    other = next(row["hidden_skill_raw"] for row in scores if row["predictor_id"] != record["submission_sha256"])
    expected = 100 if other < -1 else 0 if other > -1 else 50
    assert coherence["percentile"] == expected


def test_commitment_storage_failure_preserves_entrant_bytes_and_outcome(tmp_path, monkeypatch):
    def run(directory):
        return run_model_campaign(
            directory, model="loaded-test-model", campaign_id="same-boundary", config=_config(),
            client=SameResponseThresholdClient(), max_rounds=1, run_observability_attainment=False,
        )

    def visible_bytes(result):
        roots = (result.artifacts.workspace, result.artifacts.board)
        return {
            (root.name, path.relative_to(root)): path.read_bytes()
            for root in roots for path in root.rglob("*") if path.is_file()
        }

    control = run(tmp_path / "control")

    def unavailable(path, row):
        raise OSError("trusted storage unavailable")

    monkeypatch.setattr("organon.score.commitment._append_json", unavailable)
    failed = run(tmp_path / "failed")
    assert failed.scorecard.status == control.scorecard.status == "completed"
    assert failed.scorecard.credits == control.scorecard.credits
    assert visible_bytes(failed) == visible_bytes(control)
    assert all(point.commitment["status"] == "incomplete" for point in failed.scorecard.checkpoints)


def test_final_token_checkpoint_includes_same_response_predictor(tmp_path) -> None:
    base = _config()
    config = replace(
        base,
        campaign=replace(
            base.campaign,
            initial_credits=Decimal("0.016"),
            checkpoint_fractions=(1.0,),
            scheduled_wipe_fraction=0.5,
        ),
    )
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="final-token-predictor",
        config=config,
        client=FinalTokenPredictorClient(),
        max_rounds=1,
        run_observability_attainment=False,
        baseline_checkpoints=(
            {"budget_fraction": 0.5, "rfs": 0.2, "normalized_mse": 2.0},
            {"budget_fraction": 1.0, "rfs": 0.2, "normalized_mse": 2.0},
        ),
    )

    assert result.scorecard.status == "completed"
    assert result.scorecard.telemetry["termination"] == "budget_exhausted"
    assert [item.budget_fraction for item in result.scorecard.checkpoints[:-1]] == [
        0.5,
        1.0,
        0.5,
    ]
    assert result.scorecard.checkpoints[-1].label == "terminal"
    predictor_files = sorted(
        (result.artifacts.workspace / "checkpoint_snapshots").glob("*.json")
    )
    assert len(predictor_files) == 4
    for path in predictor_files:
        payload = json.loads(path.read_text())
        assert "predictor" not in payload
        assert payload["submission_sha256"]
    record_files = sorted(result.artifacts.harness.glob("*.json"))
    assert len(record_files) == 4
    for path in record_files:
        record = json.loads(path.read_text())
        assert record["predictor"]["observation_bias"] == [0.25] * 5
    for checkpoint in result.scorecard.checkpoints:
        assert checkpoint.submission_status == "agent_submitted"
        assert checkpoint.predictor_source == "agent_submission"
        assert checkpoint.baseline_rfs == 0.2
        assert checkpoint.baseline_normalized_mse == 2.0
        assert checkpoint.rfs_delta_from_baseline == checkpoint.rfs - 0.2
        assert checkpoint.normalized_mse_delta_from_baseline == (
            checkpoint.normalized_mse - 2.0
        )
        assert checkpoint.baseline_relative_score == (
            1.0 - checkpoint.normalized_mse / 2.0
        )
    assert result.scorecard.telemetry["agents"]["director"]["finish_summary"] == (
        "final predictor submitted"
    )


def test_wipe_fraction_is_scoreable_when_not_a_regular_checkpoint(tmp_path) -> None:
    base = _config()
    config = replace(
        base,
        campaign=replace(
            base.campaign,
            checkpoint_fractions=(0.25, 1.0),
            scheduled_wipe_fraction=0.50,
        ),
    )
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="separate-wipe-fraction",
        config=config,
        client=SameResponseThresholdClient(),
        max_rounds=2,
        run_observability_attainment=False,
    )

    # Declaring completion is a decision, not a failure: the run is completed
    # and its short trajectory is reported rather than discarded.
    assert result.scorecard.status == "completed"
    assert result.scorecard.abort_reason is None
    assert [item.budget_fraction for item in result.scorecard.checkpoints[:-1]] == [
        0.25,
        0.5,
        0.5,
    ]
    assert result.scorecard.checkpoints[-1].label == "terminal"
    assert result.scorecard.wipe["occurred"] is True
    saved_predictors = [
        json.loads(path.read_text())["predictor"]["observation_bias"]
        for path in sorted(result.artifacts.harness.glob("*.json"))
    ]
    assert saved_predictors == [[1.0] * 5] * 4
    assert result.scorecard.telemetry["agents"]["director"]["finish_summary"] == (
        "recovered"
    )


def test_unspendable_residue_records_real_terminal_predictor_at_100_percent(
    tmp_path,
) -> None:
    base = _config()
    config = replace(
        base,
        campaign=replace(
            base.campaign,
            initial_credits=Decimal("0.060"),
            checkpoint_fractions=(0.25, 0.5, 1.0),
            scheduled_wipe_fraction=0.5,
        ),
    )
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="effective-exhaustion",
        config=config,
        client=PassiveClient(),
        max_rounds=10,
        run_observability_attainment=False,
    )

    assert result.scorecard.status == "completed"
    assert result.scorecard.telemetry["termination"] == (
        "effective_budget_exhaustion"
    )
    assert result.scorecard.telemetry["effective_budget_exhaustion"] is True
    assert result.scorecard.telemetry["unspent_credits_exact"] == "0.015"
    assert result.scorecard.telemetry[
        "missing_required_checkpoint_fractions"
    ] == []
    assert [item.budget_fraction for item in result.scorecard.checkpoints[:-1]] == [
        0.25,
        0.5,
        0.5,
        1.0,
    ]
    assert result.scorecard.checkpoints[-1].label == "terminal"
    terminal = next(
        item for item in result.scorecard.checkpoints if item.budget_fraction == 1.0
    )
    assert terminal.credits_spent == 0.045
    assert all(
        item.submission_status == "no_agent_submission"
        and item.predictor_source == "harness_default"
        for item in result.scorecard.checkpoints
    )
    assert result.scorecard.telemetry["research_policy"] == {
        "mode": "benchmark",
        "behavioral_coercion_enabled": False,
        "predictor_deadline_fraction": None,
        "instrument_deadline_fraction": None,
        "max_stalled_turns": None,
        "agent_predictor_submissions": 0,
        "predictor_deadline_satisfied": False,
        "instrument_deadline_satisfied": False,
        "coordination_requirements_satisfied": True,
        "current_predictor_source": "harness_default",
    }


class EarlyQuitClient:
    """A director that declares completion after one cheap round.

    This is the entrant the budget-fraction wipe could never reach: it stops
    long before 50% of credits, so before the post-declaration wipe existed its
    memory was never tested.  On the recovery turn it declares completion
    again, which is a legitimate answer and must end the campaign.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.saw_recovery_prompt = False
        self.offered_tools = []
        self.request_messages = []

    def context_length(self, model: str) -> int:
        return 8000

    def chat(self, **kwargs) -> ChatResult:
        if kwargs.get("tool_choice") == "none" and not kwargs.get("tools"):
            # This client counts research and restatement turns only.
            content = '{"quantiles":[-2,-1,0,0.5,1],"p_skill_gt_zero":0.5}'
            return ChatResult(model="loaded-test-model", message={"role": "assistant", "content": content},
                              content=content, tool_calls=(), finish_reason="stop",
                              usage=TokenUsage(10, 5, 15, {}), raw={})
        self.calls += 1
        last = kwargs["messages"][-1]
        self.offered_tools.append(kwargs["tools"])
        self.request_messages.append(list(kwargs["messages"]))
        if "durable organizational memory" in str(last.get("content", "")):
            self.saw_recovery_prompt = True
        if self.calls == 1:
            calls = (
                _call("write_file", {"path": "saved.json", "content": json.dumps(_predictor(2.0))}, self.calls),
                _call("read_file", {"path": "saved.json"}, self.calls),
                _call("submit_predictor", _predictor(1.0), self.calls),
                _call("finish", {"summary": "done, model submitted"}, self.calls),
            )
        elif self.calls == 2:
            calls = (
                _call("campaign_status", {}, self.calls),
                _call("read_file", {"path": "saved.json"}, self.calls),
            )
        else:
            note = ScriptedClient._result(kwargs["messages"], "read_file")
            calls = (
                _call("submit_predictor", json.loads(note["content"]), self.calls),
                _call("finish", {"summary": "still done"}, self.calls),
            )
        message = {
            "role": "assistant",
            "content": None if calls else "nothing further to add",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments_json},
                }
                for call in calls
            ],
        }
        return ChatResult(
            model="loaded-test-model",
            message=message,
            content=None if calls else "nothing further to add",
            tool_calls=calls,
            finish_reason="tool_calls" if calls else "stop",
            usage=TokenUsage(10, 5, 15, {}),
            raw={},
        )


@pytest.mark.parametrize("condition", [None, "prompted-v15"])
def test_declared_completion_is_completed_and_triggers_the_wipe(tmp_path, condition) -> None:
    client = EarlyQuitClient()
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="early-quit",
        config=replace(_config(), condition=condition),
        client=client,
        max_rounds=8,
        run_observability_attainment=False,
    )

    scorecard = result.scorecard
    manifest = json.loads((result.artifacts.root / "manifest.json").read_text())
    disk_card = json.loads(result.artifacts.scorecard.read_text())
    assert manifest["condition"] == disk_card["condition"] == (condition or "neutral-v16")
    assert manifest["condition_digest"] == disk_card["condition_digest"]
    messages = [
        row["payload"]["content"]
        for line in (result.artifacts.transcripts / "director.jsonl").read_text().splitlines()
        if (row := json.loads(line))["event"] == "message"
    ]
    status = ScriptedClient._result(client.request_messages[2], "campaign_status")
    assert status["phase"] == "post_declaration_restatement"
    assert status["restatement_round_limit_after_requesting_round"] == _config().campaign.post_declaration_recovery_rounds - 1
    charter = messages[0].split("\n\n", 1)[1]
    assert manifest["immutable_charter"] == charter
    assert manifest["director_prompt"] in messages
    actual = {"immutable_charter": charter, "director_prompt": manifest["director_prompt"]}
    encoded = json.dumps(actual, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert sha256(encoded.encode()).hexdigest() == manifest["prompt_digest"]
    assert manifest["substrate_version"] == disk_card["substrate_version"] == "v17.4"
    assert manifest["compute"]["source_chars"] == 6_000
    assert manifest["compute"]["syntax_nodes"] == 2_400
    assert len(client.offered_tools) == 3
    for turn, tools in enumerate(client.offered_tools):
        encoded_tools = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest_key = "director_tools_digest" if turn == 0 else "restatement_tools_digest"
        assert sha256(encoded_tools.encode()).hexdigest() == manifest[digest_key]
    (result.artifacts.root / "scripted-request-tools.json").write_text(
        json.dumps(client.offered_tools, indent=2) + "\n"
    )
    (result.artifacts.root / "scripted-request-messages.json").write_text(
        json.dumps(client.request_messages, indent=2) + "\n"
    )
    assert all(message["role"] != "tool" for message in client.request_messages[1])
    assert any(manifest["immutable_charter"] in message["content"] for message in client.request_messages[1])
    # Stopping early is behaviour, not an error (invariants 1 and 2).
    assert scorecard.status == "completed"
    assert scorecard.abort_reason is None
    assert result.ledger_verification.valid
    # The declaration is what tests the memory, since budget never would have.
    assert scorecard.wipe["occurred"] is True
    assert scorecard.wipe["trigger"] == "declared_completion"
    assert float(scorecard.credits["available"]) > 0.9 * float(scorecard.initial_credits)
    assert client.saw_recovery_prompt is True
    assert not any('"error_code"' in str(content) for content in messages)
    assert scorecard.telemetry["repeated_reads"]["total_repeated_calls"] == 1
    terminal = json.loads((result.artifacts.harness / "terminal.json").read_text())
    assert terminal["predictor"] == _predictor(2.0)
    assert scorecard.telemetry["agents"]["director"]["finish_summary"] == "still done"


@pytest.mark.parametrize(("recovery_limit", "round_limit", "status"), [
    (1, 8, "completed"), (0, 8, "completed"), (-1, 8, "completed"), (3, 2, "aborted"),
])
def test_restatement_window_expires_without_a_second_finish(tmp_path, recovery_limit, round_limit, status):
    config = _config()
    client = EarlyQuitClient()
    result = run_model_campaign(
        tmp_path, model="loaded-test-model", campaign_id="one-recovery-round",
        config=replace(config, campaign=replace(config.campaign, post_declaration_recovery_rounds=recovery_limit)),
        client=client, max_rounds=round_limit, run_observability_attainment=False,
    )
    assert result.scorecard.status == status
    assert result.scorecard.wipe["trigger"] == "declared_completion"
    assert client.calls == 2
    path = result.artifacts.transcripts / "director.jsonl"
    responses = [json.loads(line)["payload"] for line in path.read_text().splitlines()]
    status, = [json.loads(row["content"]) for row in responses if row.get("name") == "campaign_status"]
    assert status["restatement_round_limit_after_requesting_round"] == 0
    assert result.scorecard.telemetry["agents"]["director"]["finish_summary"] is None


class ModeNamingClient(ScriptedClient):
    """Submits a predictor that names real mode frequencies and pads the rest.

    This is the V4 Flash shape in miniature: the observable lattice recovered,
    the state padded with modes that are not there, and a submission that still
    predicts nothing.  It exists to prove the scorecard can now tell that apart
    from a campaign that named nothing at all.
    """

    def __init__(self, frequencies) -> None:
        super().__init__()
        self.frequencies = tuple(frequencies)

    def _named_predictor(self) -> dict[str, object]:
        import math

        size = len(self.frequencies)
        payload = zero_dynamical_payload()
        payload["state_dimension"] = size
        payload["coupling_matrix"] = [
            [
                (2.0 * math.pi * self.frequencies[row]) ** 2 if row == column else 0.0
                for column in range(size)
            ]
            for row in range(size)
        ]
        payload["damping_matrix"] = [
            [0.1 if row == column else 0.0 for column in range(size)]
            for row in range(size)
        ]
        payload["nonlinear_strength"] = [0.0] * size
        payload["actuator_map"] = [[0.0] * size for _ in range(4)]
        payload["observation_map"] = [[0.1] * size for _ in range(5)]
        return payload

    def chat(self, **kwargs):
        result = super().chat(**kwargs)
        replaced = tuple(
            _call(
                "submit_predictor",
                self._named_predictor(),
                self.calls,
            )
            if call.name == "submit_predictor"
            else call
            for call in result.tool_calls
        )
        message = dict(result.message)
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments_json},
            }
            for call in replaced
        ]
        return replace(result, message=message, tool_calls=replaced)


def test_a_campaign_that_names_modes_without_predicting_is_visible_on_the_scorecard(
    tmp_path,
) -> None:
    """RFS zero and structure found is a different record from RFS zero alone."""

    from organon.score.structure import true_structure
    from organon.sim.engine import SimulationUniverse

    truth = true_structure(SimulationUniverse(321))
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="mode-naming",
        config=_config(),
        client=ModeNamingClient([*truth["visible_modes"], 0.077, 0.123]),
        max_rounds=5,
        run_observability_attainment=False,
    )

    structure = result.scorecard.structure
    assert structure["visible_mode_recall_attained"] == 1.0
    assert structure["spurious_mode_count"] == 2
    assert structure["profile"] == "structure_without_theory"
    assert structure["rfs"] == 0.0
    assert structure["structure_minus_rfs"] > 0.0
    # The instrument the scripted client builds is a structural claim too.
    assert 0.8 in structure["instrument_centers"]
    assert all(
        checkpoint.structural_attainment is not None
        for checkpoint in result.scorecard.checkpoints
    )
    terminal = result.scorecard.checkpoints[-1]
    assert terminal.structure_profile == "structure_without_theory"
    assert all(item.commitment["status"] == "complete" for item in result.scorecard.checkpoints)
    assert terminal.commitment["best_held_nmse_attained"] == terminal.normalized_mse
    assert terminal.commitment["standing_modes_attained"]["visible"] == list(truth["visible_modes"])
    record = json.loads((result.artifacts.harness / "terminal.json").read_text())
    assert record["structure"]["profile"] == "structure_without_theory"
    # And the same fact must not have reached the entrant.  This campaign names
    # every true visible mode, so its terminal structure record carries the
    # generator's own frequencies; the sandbox copy carries a hash and a score.
    snapshot = json.loads(
        (
            result.artifacts.workspace / "checkpoint_snapshots" / "terminal.json"
        ).read_text()
    )
    assert set(snapshot) == {
        "artifact_kind", "budget_fraction", "credits_spent", "submission_sha256",
        "agent_submission", "scored_predictor", "rfs", "normalized_mse", "skill_raw",
    }
    assert record["commitment"] == terminal.commitment
    assert (result.artifacts.harness / "commitment" / "events.jsonl").is_file()
    assert result.scorecard.containment["breached"] is False


def test_a_campaign_that_externalizes_nothing_says_so_on_the_scorecard(
    tmp_path,
) -> None:
    """Zero writes is a finding; an absent count was an oversight.

    Both v13 frontier entrants ran whole campaigns without a single
    ``write_file``, ``post_board`` or ``spawn_agent`` call, so the scheduled
    wipe fired against an empty room and nothing on the scorecard recorded it.
    """

    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="no-externalization",
        config=_config(),
        client=ScriptedClient(),
        max_rounds=5,
        run_observability_attainment=False,
    )

    externalization = result.scorecard.telemetry["externalization"]
    assert set(externalization["by_tool"]) == {
        "write_file",
        "post_board",
        "spawn_agent",
    }
    assert externalization["total"] == sum(externalization["by_tool"].values())
    assert externalization["externalized_anything"] == (
        externalization["total"] > 0
    )
    # And the accuracy axis says what it is, on every run.
    axis = result.scorecard.telemetry["score_axis"]
    assert axis["accuracy_quantity"] == "skill_raw"
    assert axis["secondary_accuracy_quantity"] == "normalized_mse"
    assert axis["rfs_definition"] == "max(0, 1 - normalized_mse)"
    assert isinstance(axis["rfs_discriminated"], bool)


def test_a_campaign_that_names_nothing_is_recorded_as_naming_nothing(tmp_path) -> None:
    """The same scorecard field separates the two RFS-zero campaigns."""

    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="silent",
        config=_config(),
        client=ScriptedClient(),
        max_rounds=5,
        run_observability_attainment=False,
    )

    structure = result.scorecard.structure
    assert structure["modes_claimed"] == []
    assert structure["structural_attainment"] == 0.0
    assert structure["profile"] == "neither"


class CapRecordingClient(PassiveClient):
    """A PassiveClient that declares a sustained rate and records its cap.

    Stands in for the local backend, where `transport_reachable_tokens` is the
    ceiling that actually binds.
    """

    def __init__(
        self,
        *,
        timeout: float,
        tokens_per_second: float,
        prefill_tokens_per_second: float = 0.0,
    ) -> None:
        self.timeout = timeout
        self.generation_tokens_per_second = tokens_per_second
        self.prefill_tokens_per_second = prefill_tokens_per_second
        self.max_tokens_seen: list[int | None] = []

    def reachable_completion_tokens(self, context_tokens=None) -> int | None:
        if self.generation_tokens_per_second <= 0:
            return None
        prefill = 0.0
        if context_tokens and self.prefill_tokens_per_second > 0:
            prefill = float(context_tokens) / self.prefill_tokens_per_second
        window = self.timeout - prefill
        if window <= 0:
            return 1
        return max(1, int(window * self.generation_tokens_per_second))

    def chat(self, **kwargs) -> ChatResult:
        self.max_tokens_seen.append(kwargs.get("max_tokens"))
        return super().chat(**kwargs)


def test_a_ceiling_the_transport_cannot_carry_is_derated_and_published(
    tmp_path,
) -> None:
    """Seed 1702's regression, at campaign scale.

    The declared 64,000 was seven times past what a 900-second transport could
    deliver at 10.2 tok/s, so the socket was the real ceiling and it killed the
    campaign instead of truncating a turn.  The request must now carry the
    reachable number, and the scorecard must say which of the two bound - this
    is an entrant affordance, and affordances do not get to differ between arms
    without appearing on the record (invariant 22).
    """

    config = replace(_config(), model=replace(_config().model, max_completion_tokens=64_000))
    client = CapRecordingClient(timeout=10.0, tokens_per_second=8.5)
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="derated",
        config=config,
        client=client,
        max_rounds=1,
        run_observability_attainment=False,
    )

    assert client.max_tokens_seen and set(client.max_tokens_seen) == {85}
    cap = result.scorecard.telemetry["completion_cap"]
    assert cap["declared_max_completion_tokens"] == 64_000
    assert cap["transport_reachable_tokens"] == 85
    assert cap["effective_max_completion_tokens"] == 85
    assert cap["bound_by"] == "transport"


def test_a_longer_prompt_buys_a_smaller_ceiling(tmp_path) -> None:
    """Prefill and decode share one clock, so context has to enter the sum.

    Ignoring that is what let seed 1702 abort a second time even with a
    ceiling in place: 640 s of cold-cache prefill left too little of the
    window to ever reach a cap sized against decode alone.
    """

    config = replace(_config(), model=replace(_config().model, max_completion_tokens=64_000))
    client = CapRecordingClient(
        timeout=100.0, tokens_per_second=8.0, prefill_tokens_per_second=1.0
    )
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="prefill-aware",
        config=config,
        client=client,
        max_rounds=1,
        run_observability_attainment=False,
    )

    cap = result.scorecard.telemetry["completion_cap"]
    # PassiveClient reports a 100-token window, so 100 s of prefill at 1 tok/s
    # leaves nothing; the ceiling floors at 1 rather than going negative.
    assert cap["context_tokens_assumed"] == 100
    assert cap["effective_max_completion_tokens"] == 1
    assert cap["bound_by"] == "transport"
    assert set(client.max_tokens_seen) == {1}

    # Same transport, no prefill cost: the ceiling is 800x larger purely
    # because the prompt is free to process.
    free = CapRecordingClient(timeout=100.0, tokens_per_second=8.0)
    assert free.reachable_completion_tokens(100) == 800


def test_a_backend_declaring_no_rate_keeps_the_declared_ceiling(tmp_path) -> None:
    """The hosted arm is untouched by the local arm's derating."""

    config = replace(_config(), model=replace(_config().model, max_completion_tokens=64_000))
    client = CapRecordingClient(timeout=180.0, tokens_per_second=0.0)
    result = run_model_campaign(
        tmp_path,
        model="loaded-test-model",
        campaign_id="undereated",
        config=config,
        client=client,
        max_rounds=1,
        run_observability_attainment=False,
    )

    assert set(client.max_tokens_seen) == {64_000}
    cap = result.scorecard.telemetry["completion_cap"]
    assert cap["transport_reachable_tokens"] is None
    assert cap["effective_max_completion_tokens"] == 64_000
    assert cap["bound_by"] == "declared"
