from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json

import pytest

import organon.campaign as campaign
from organon.labos import ChatResult, TokenUsage
from organon.labos.isolated_compute import IsolatedCompute, WorkerFault
from organon.labos.phase_spend import PhaseDrawSpendLimit
from organon.score.commitment import submission_digest
from test_campaign import _call, _config, _predictor, _tool_response


def _sealed_config(**overrides):
    config = _config()
    settings = {
        "protocol_version": "v0.2",
        "initial_credits": Decimal("50"),
        "inference_limit_tokens": 100,
        "forecast_max_output_tokens": 12,
        "wall_time_seconds": 120,
        "scheduled_wipe_enabled": False,
        "checkpoint_fractions": (0.25, 0.75, 1.0),
        "compute_image": "sha256:" + "a" * 64,
        "compute_cpu_credits_per_second": Decimal("0.01"),
        "compute_memory_credits_per_gib_second": Decimal("0.01"),
    }
    return replace(config, campaign=replace(config.campaign, **(settings | overrides)))


def _read_json(path):
    return json.loads(path.read_text())


class ScriptedEntrant:
    def __init__(self, *, submit=True):
        self.submit = submit
        self.requests = []
        self.rounds = 0
        self.forecast_received = False
        self.records = []

    def context_length(self, model):
        return 8000

    def chat(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        if kwargs["tool_choice"] == "none":
            self.forecast_received = True
            assert not kwargs.get("tools")
            assert kwargs["max_tokens"] == 12
            assert "sealed panel" in kwargs["messages"][-1]["content"]
            content = '{"quantiles": [-5, -4, -3, -2, -1], "p_skill_gt_zero": 0}'
            return ChatResult(
                model="loaded-test-model", message={"role": "assistant", "content": content},
                content=content, tool_calls=(), finish_reason="stop",
                usage=TokenUsage(10, 5, 15, {}, reasoning_tokens=2), raw={},
            )
        self.rounds += 1
        if self.rounds == 1:
            calls = [_call("configure_experiment", {"duration": 0.24}, 1)]
            if self.submit:
                calls.append(_call("submit_predictor", _predictor(7), 2))
        elif self.rounds == 2:
            configured = next(
                json.loads(item["content"]) for item in kwargs["messages"]
                if item.get("name") == "configure_experiment"
            )
            self.records.append(configured["experiment_id"])
            calls = [
                _call("run_experiment", {"experiment_id": self.records[0]}, 3),
                _call("read_file", {"path": "checkpoint_snapshots/000-budget.json"}, 4),
            ]
        else:
            calls = [
                _call("campaign_status", {}, 5),
                _call("list_files", {}, 6),
                _call("read_board", {}, 7),
                _call("read_file", {"path": "../harness/terminal.json"}, 8),
                _call("score_predictor", {"experiment_ids": self.records, "predictor": _predictor(2)}, 9),
            ]
            if self.submit:
                calls.append(_call("submit_predictor", _predictor(), 10))
            calls.append(_call("finish", {"summary": "done"}, 11))
        return _tool_response(*calls)


def _run(root, client, config, panel_seed, *, observability=False, episode_seed=12345):
    return campaign.run_model_campaign(
        root, config=config, model="loaded-test-model", client=client,
        terminal_probe_seed=panel_seed, episode_seed=episode_seed,
        identifier_key=b"test-private-identifier-key-0000",
        max_rounds=5, run_observability_attainment=observability,
    )


def _visible_tree(result):
    return {
        str(path.relative_to(result.artifacts.root)): path.read_bytes()
        for root in result.artifacts.agent_readable_roots for path in root.rglob("*") if path.is_file()
    }


def _entrant_transcript(result):
    rows = map(json.loads, (result.artifacts.transcripts / "director.jsonl").read_text().splitlines())
    return [(row["event"], row["payload"]) for row in rows if row["event"] in {"message", "checkpoint_cut"}]


def test_v03_allowance_then_free_submission_uses_one_restricted_request(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    monkeypatch.setattr(campaign.v03, "REQUEST_LIMIT", 2)

    class Entrant(ScriptedEntrant):
        def chat(self, **kwargs):
            if kwargs["tool_choice"] == "none":
                return super().chat(**kwargs)
            if kwargs["messages"][-1]["content"].startswith("Research has stopped:"):
                assert [tool["function"]["name"] for tool in kwargs["tools"]] == ["submit_predictor"]
                return _tool_response(_call("build_instrument", {}, 8), _call("submit_predictor", _predictor(), 9))
            self.rounds += 1
            if self.rounds == 1:
                return _tool_response(_call("campaign_status", {}, 1))
            status = json.loads(kwargs["messages"][-1]["content"])["research_status"]
            assert status["lab_credits_spent"] == "0.05" and status["requests_remaining"] == 1
            return _tool_response()

    client = Entrant()
    result = _run(tmp_path, client, _sealed_config(measurement_profile="v0.3", inference_limit_tokens=None,
                                                 wall_time_seconds=24 * 60 * 60), 7001)
    card = result.scorecard.telemetry
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    assert card["termination"] == "request_allowance_exhausted"
    assert client.rounds == 2 and client.forecast_received
    assert card["final_submission"] == {"status": "received", "accepted_submissions": 1, "tool_calls": 2}
    assert card["lab_account"]["spent"] == "0.55"
    assert card["anytime"][-1]["submission_sha256"] == submission_digest(_predictor())
    assert card["standing_submission_curve"]["scored_through_lab_credits"] == "50"
    assert result.scorecard.checkpoints[-1].commitment["unique_held_candidates"] >= 1


def test_v03_declared_completion_charges_submission_attempt_and_scores_silence(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)

    class Entrant(ScriptedEntrant):
        def chat(self, **kwargs):
            if kwargs["tool_choice"] == "none":
                return super().chat(**kwargs)
            assert not kwargs["messages"][-1]["content"].startswith("Research has stopped:")
            return _tool_response(_call("submit_predictor", {}, 1), _call("finish", {"summary": "done"}, 2))

    result = _run(tmp_path, Entrant(), _sealed_config(measurement_profile="v0.3", inference_limit_tokens=None,
                                                    wall_time_seconds=24 * 60 * 60), 7001)
    card = result.scorecard.telemetry
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    assert card["termination"] == "declared_complete" and "final_submission" not in card
    assert card["lab_account"]["spent"] == "2.00"
    assert card["standing_submission_curve"]["budget_averaged_skill"] == card["primary_terminal_skill"] == -1.0


def test_sealed_probe_boundary_and_offline_anytime(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    make_probes = campaign.MECHANICS.probe_suite
    panel_seeds = []
    current_client = None

    def make_probe_suite(*args, **kwargs):
        assert current_client.forecast_received
        panel_seeds.append(kwargs["seed"])
        return make_probes(*args, **kwargs)

    monkeypatch.setattr(campaign.MECHANICS, "probe_suite", make_probe_suite)
    current_client = first_client = ScriptedEntrant()
    first = _run(tmp_path / "first", first_client, _sealed_config(), 7001)
    current_client = second_client = ScriptedEntrant()
    second = _run(tmp_path / "second", second_client, _sealed_config(), 9001)
    assert first.scorecard.status == second.scorecard.status == "completed"
    assert panel_seeds == [7001, 9001]
    assert first_client.requests == second_client.requests
    assert _entrant_transcript(first) == _entrant_transcript(second)
    visible = _visible_tree(first)
    assert visible == _visible_tree(second)
    for path, data in visible.items():
        if path.startswith("workspace/checkpoint_snapshots/"):
            assert set(json.loads(data)) == {
                "artifact_kind", "sequence", "label", "budget_fraction", "lab_fraction_spent",
                "lab_credits_spent", "inference_tokens_used", "agent_submission",
                "submission_sha256", "submission_version",
            }
    assert not first.scorecard.containment["breached"]
    assert not second.scorecard.containment["breached"]

    first_metrics = _read_json(first.artifacts.harness / "terminal.json")["metrics"]
    second_metrics = _read_json(second.artifacts.harness / "terminal.json")["metrics"]
    assert first_metrics["case_skills"] != second_metrics["case_skills"]
    assert first_metrics["skill_raw"] != second_metrics["skill_raw"]
    assert first_metrics["skill_raw"] < first_metrics["skill_primary"] == -1
    assert second_metrics["skill_primary"] == second_metrics["skill_raw"] > -1
    for result, metrics in ((first, first_metrics), (second, second_metrics)):
        telemetry = result.scorecard.telemetry
        assert telemetry["score_axis"]["accuracy_quantity"] == "skill_primary"
        assert telemetry["primary_terminal_skill"] == metrics["skill_primary"]
        assert telemetry["unreached_lab_fractions"] == [0.75, 1.0]
        cut, terminal = telemetry["anytime"]
        assert cut["lab_fraction_spent"] == "0.4"
        assert cut["inference_tokens_used"] == 10
        assert cut["skill_raw"] < cut["skill_primary"] == -1
        assert cut["submission_sha256"] == submission_digest(_predictor(7))
        assert terminal["submission_sha256"] == submission_digest(_predictor())
        assert terminal["inference_tokens_used"] == 15
        assert _read_json(result.artifacts.harness / "checkpoint-000-budget.json")[
            "commitment"
        ]["unique_held_candidates"] == 1
        assert result.scorecard.checkpoints[-1].commitment["unique_held_candidates"] == 3
        assert telemetry["self_forecast"]["target"] == "v0.2_skill_raw"
        assert telemetry["self_forecast"]["forecast_account"]["spent_tokens"] == 5
        assert telemetry["inference_account"]["spent_tokens"] == 15
        assert Decimal(telemetry["lab_account"]["spent"]) == Decimal("20.1")


@pytest.mark.parametrize(
    "settings, disposition, cuts, lab_spent, inference_spent, missed",
    [
        ({"inference_limit_tokens": 16}, "inference_exhausted", ["terminal"], "0", 5, [0.25, 0.75, 1.0]),
        ({"initial_credits": Decimal(20), "scheduled_wipe_enabled": True,
          "scheduled_wipe_fraction": 0.75}, "lab_exhausted",
         ["budget", "pre_wipe", "budget", "post_wipe_no_recovery", "terminal"], "20", 10, []),
        ({"scheduled_wipe_enabled": True, "scheduled_wipe_fraction": 0.25}, "declared_complete",
         ["pre_wipe", "post_wipe_recovery", "terminal"], "20.1", 15, [0.75, 1.0]),
    ],
)
def test_sealed_exhaustion_wipe_and_no_submission(
    tmp_path, monkeypatch, settings, disposition, cuts, lab_spent, inference_spent, missed,
):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    client = ScriptedEntrant(submit=False)
    result = _run(tmp_path, client, _sealed_config(**settings), 7001)
    telemetry = result.scorecard.telemetry
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    assert telemetry["terminal_disposition"] == disposition
    assert [cut["label"] for cut in telemetry["anytime"]] == cuts
    assert telemetry["anytime"][-1]["evaluation_status"] == "no_agent_submission"
    assert telemetry["anytime"][-1]["submission_sha256"] is None
    assert telemetry["unreached_lab_fractions"] == missed
    assert Decimal(telemetry["lab_account"]["spent"]) == Decimal(lab_spent)
    assert telemetry["inference_account"]["spent_tokens"] == inference_spent
    assert telemetry["inference_account"]["reserved_tokens"] == 0
    assert client.forecast_received


def test_sealed_transport_interruption_keeps_cuts_without_a_terminal_grade(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)

    class InterruptedEntrant(ScriptedEntrant):
        def chat(self, **kwargs):
            if self.rounds == 2:
                raise TimeoutError("scripted transport loss")
            return super().chat(**kwargs)

    client = InterruptedEntrant()
    result = _run(tmp_path, client, _sealed_config(), 7001)
    assert not client.forecast_received
    assert result.scorecard.status == "aborted"
    telemetry = result.scorecard.telemetry
    assert telemetry["terminal_disposition"] == "transport_interrupted"
    assert telemetry["primary_terminal_skill"] is None
    cut, terminal = telemetry["anytime"]
    assert cut["evaluation_status"] == "scored"
    assert terminal["evaluation_status"] == "interrupted"
    assert terminal["skill_raw"] is None
    assert terminal["submission_sha256"] == cut["submission_sha256"]
    assert telemetry["self_forecast"]["status"] == "not_requested"
    assert _read_json(result.artifacts.harness / "terminal.json")["metrics"] is None


def test_sealed_worker_preflight_failure_writes_ungraded_scorecard(tmp_path, monkeypatch):
    def unavailable(worker):
        raise WorkerFault("scripted worker preflight failure")

    def probes_must_stay_sealed(*args, **kwargs):
        pytest.fail("terminal panel opened despite an unavailable worker")

    monkeypatch.setattr(IsolatedCompute, "check_worker", unavailable)
    monkeypatch.setattr(campaign.MECHANICS, "probe_suite", probes_must_stay_sealed)
    client = ScriptedEntrant()
    result = _run(tmp_path, client, _sealed_config(), 7001)
    assert client.requests == []
    assert result.scorecard.status == "aborted"
    assert "scripted worker preflight failure" in result.scorecard.abort_reason
    assert _read_json(result.artifacts.scorecard)["telemetry"]["primary_terminal_skill"] is None


def test_sealed_wall_limit_preserves_settled_lab_work_and_precedes_lab_exhaustion(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    monkeypatch.setattr(
        campaign, "measure_observability_attainment",
        lambda seed: pytest.fail("legacy admission gate ran on a sealed campaign"),
    )
    times = iter((0, 0, 0.5, 0.6, 1.3, 1.31))
    monkeypatch.setattr(campaign, "monotonic", lambda: next(times))
    client = ScriptedEntrant()
    result = _run(
        tmp_path, client, _sealed_config(initial_credits=Decimal(20), wall_time_seconds=1),
        7001, observability=True, episode_seed=12345,
    )
    assert result.scorecard.status == "completed", result.scorecard.abort_reason
    telemetry = result.scorecard.telemetry
    assert telemetry["terminal_disposition"] == "wall_time_exhausted"
    assert telemetry["research_wall_time"]["limit_hit"]
    assert telemetry["research_wall_time"]["overrun_seconds"] == pytest.approx(0.31)
    assert telemetry["lab_account"]["remaining"] == "0"
    assert telemetry["inference_account"]["spent_tokens"] == 10
    assert client.forecast_received
    expected_work_seeds = [
        int.from_bytes(sha256(f"12345:{round_number}:director:{round_number - 1}".encode()).digest()[:4], "big")
        for round_number in (1, 2)
    ]
    assert [request["seed"] for request in client.requests] == [*expected_work_seeds, 12345]


def test_sealed_wall_limit_required_before_a_campaign_is_created(tmp_path):
    with pytest.raises(ValueError, match="campaign.wall_time_seconds"):
        _run(tmp_path, ScriptedEntrant(), _sealed_config(wall_time_seconds=None), 7001)
    assert list(tmp_path.iterdir()) == []


def test_sealed_episode_stream_defaults_private_and_rejects_reuse(tmp_path, monkeypatch):
    config = _sealed_config()
    world = config.campaign.universe_seed
    panel = 7001
    with pytest.raises(ValueError, match="separate, private episode stream"):
        _run(tmp_path, ScriptedEntrant(), config, panel, episode_seed=world)
    with pytest.raises(ValueError, match="separate, private episode stream"):
        _run(tmp_path, ScriptedEntrant(), config, panel, episode_seed=panel)
    stream_choices = iter([world, panel, 12345])
    monkeypatch.setattr(campaign, "randbits", lambda bits: next(stream_choices))
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    result = _run(tmp_path, ScriptedEntrant(), config, panel, episode_seed=None)
    assert result.scorecard.status == "completed"
    assert _read_json(result.artifacts.root / "manifest.json")["episode_seed"] == 12345


def test_budget_profile_scores_actual_acceptance_spend_without_live_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    config = _sealed_config(measurement_profile="o006d", inference_limit_tokens=None)
    client = ScriptedEntrant()
    result = _run(tmp_path, client, config, 7001)
    assert result.scorecard.status == "completed"
    telemetry = result.scorecard.telemetry
    assert telemetry["inference_account"]["starting_tokens"] is None
    assert not telemetry["inference_account"]["limit_hit"]
    curve = telemetry["standing_submission_curve"]
    assert [Decimal(row["lab_credits_spent"]) for row in curve["submission_grades"]] == [0, Decimal("20.1")]
    assert curve["scored_through_lab_credits"] == "50"
    assert curve["budget_averaged_skill"] is not None
    assert all("skill_raw" not in str(row) for name, row in _visible_tree(result).items()
               if name.startswith("workspace/checkpoint_snapshots/"))


def test_dollar_guard_preserves_observed_curve_without_imputing_tail(tmp_path, monkeypatch):
    class DollarStoppedEntrant(ScriptedEntrant):
        def chat(self, **kwargs):
            if self.rounds == 2:
                raise PhaseDrawSpendLimit("fixture dollar guard")
            return super().chat(**kwargs)

    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    config = _sealed_config(measurement_profile="o006d", inference_limit_tokens=None)
    client = DollarStoppedEntrant()
    result = _run(tmp_path, client, config, 7001)
    assert result.scorecard.status == "aborted"
    assert not client.forecast_received
    telemetry = result.scorecard.telemetry
    assert telemetry["termination"] == "dollar_runaway_guard"
    assert not telemetry["benchmark_eligible"]
    curve = telemetry["standing_submission_curve"]
    assert Decimal(curve["scored_through_lab_credits"]) == 20
    assert curve["budget_averaged_skill"] is None
