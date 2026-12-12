import json
import math

import pytest

from organon.score.phase1_receipts import _log_gap, campaign_receipt, ladder_reference, replay_counts


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "ladder.json"
    names = ["calibrated-silence", "naive-fit-raw", "drive-sweep-fit", "instrument-only-static", "oracle"]
    write(path, {
        "schema_version": "organon.calibration-ladder.v6", "accepted": True,
        "universe_seed": 1701, "difficulty_stratum": "medium",
        "rungs": [{"name": name, "normalized_mse": score} for name, score in zip(names, (2, 3, 4, 5, .05))],
        "diagnostics": {"constant_predictor_nmse_bound": 1.75, "harness_default_nmse": 5.0},
    })
    result = ladder_reference(path)
    assert result["strongest_non_oracle_rung"] == "calibrated-silence"
    assert result["margin_below_constant_nmse"] == -0.25
    assert result["margin_below_constant_percent"] == pytest.approx(-100 * .25 / 1.75)
    assert list(result["rung_nmse"]) == names
    return result


@pytest.fixture
def campaign(tmp_path):
    directory = tmp_path / "campaigns" / "seed-1701" / "model"
    (directory / "transcripts").mkdir(parents=True)
    (directory / "transcripts/director.jsonl").touch()
    write(directory / "scorecard.json", {
        "status": "completed", "condition": "neutral-v16", "model": "test", "universe_seed": 1701,
        "telemetry": {}, "containment": {"breached": False}, "accuracy_reference": {"best_constant_bound": 1.75},
    })
    journal = directory / "harness/commitment"
    events = [
        ("score_predictor", False, "failed"), ("write_file", True, "held"), ("submit_predictor", True, "old"),
        ("submit_predictor", True, "last"),
    ]
    lines(journal / "events.jsonl", [
        {"sequence": i, "source": event, "held_observation": ok, "predictor_ids": [key]}
        for i, (event, ok, key) in enumerate(events, 1)
    ])
    lines(journal / "hidden-scores.jsonl", [
        {"predictor_id": key, "hidden_nmse_attained": score}
        for key, score in {"failed": 0.1, "held": 0.8, "old": 1.2, "last": 1.75}.items()
    ])
    write(directory / "harness/terminal.json", {
        "normalized_mse": 1.75, "agent_submission": True, "commitment": {
            "numeric_status": "complete", "through_event": 4, "best_held_nmse_attained": .8,
            "terminal_nmse_source": "agent_submission",
        },
    })
    return directory


def test_held_submitted_and_terminal_are_distinct_even_at_bound(campaign, reference):
    row = campaign_receipt(campaign, reference)
    assert row["ever_held_below_best_constant"] and row["ever_submitted_below_best_constant"]
    assert row["terminal_submission_below_best_constant"] is False
    assert row["designated_diagnostic"] is False
    assert row["diagnostic_measurements"] is None
    assert row["best_submitted_nmse_attained"] == 1.2
    assert row["terminal_nmse"] == 1.75
    assert row["construction_gap"] == pytest.approx(math.log(.8 / 2))
    assert row["conversion_gap"] == pytest.approx(math.log(1.75 / .8))


def test_running_receipt_can_precede_reference_initialization(campaign, reference):
    path = campaign / "scorecard.json"
    card = json.loads(path.read_bytes())
    card.update(status="running", accuracy_reference={})
    write(path, card)
    (campaign / "harness/terminal.json").unlink()
    row = campaign_receipt(campaign, reference)
    assert row["best_constant_reference_as_recorded"] is None
    assert row["best_constant_bound"] == reference["best_constant_bound"]
    assert row["ever_held_below_best_constant"] is None
    card["status"] = "completed"
    write(path, card)
    with pytest.raises(ValueError, match="calibration ladder disagree"):
        campaign_receipt(campaign, reference)


def test_phase_rollup_compares_old_and_new_scores_to_the_corrected_bound(campaign, reference, tmp_path):
    from organon.score.phase1_receipts import phase_receipts

    original = json.loads((tmp_path / "ladder.json").read_text())
    for seed in (1701, 1702, 1703):
        for directory, bound in (("ladder", 1.75), ("ladder-v16.2", 1.1)):
            original["universe_seed"] = seed
            original["diagnostics"]["constant_predictor_nmse_bound"] = bound
            write(tmp_path / directory / f"seed-{seed}" / "calibration-ladder.json", original)
    row, = phase_receipts(tmp_path)["campaigns"]
    assert row["best_constant_reference_as_recorded"] == 1.75
    assert row["best_constant_bound"] == 1.1
    assert row["ever_submitted_below_best_constant"] is False
    path = campaign / "scorecard.json"
    card = json.loads(path.read_text())
    card["substrate_version"] = "v16.2"
    write(path, card)
    with pytest.raises(ValueError, match="calibration ladder disagree"):
        phase_receipts(tmp_path)
    card["accuracy_reference"]["best_constant_bound"] = 1.1
    write(path, card)
    row, = phase_receipts(tmp_path)["campaigns"]
    assert row["best_constant_reference_as_recorded"] == row["best_constant_bound"] == 1.1


def test_default_is_never_an_entrant_submission(campaign, reference):
    file = campaign / "harness/terminal.json"
    snapshot = json.loads(file.read_text())
    snapshot.update(normalized_mse=5.0, agent_submission=False)
    snapshot["commitment"].update(through_event=2, terminal_nmse_source="harness_default")
    write(file, snapshot)
    row = campaign_receipt(campaign, reference)
    assert row["ever_held_below_best_constant"]
    assert row["ever_submitted_below_best_constant"] is False
    assert row["terminal_submission_below_best_constant"] is False
    assert row["best_submitted_nmse_attained"] is None
    assert row["terminal_source"] == "harness_default"
    assert row["conversion_gap"] == pytest.approx(math.log(5.0 / .8))


def test_operator_stopped_diagnostic_reports_frozen_terminal_only_in_diagnostics(campaign, reference):
    file = campaign / "scorecard.json"
    card = json.loads(file.read_text())
    card.update(status="aborted", telemetry={"termination": "operator_stopped", "benchmark_eligible": False})
    write(file, card)
    row = campaign_receipt(campaign, reference)
    assert row["attempt_status"] == "operator_stopped" and row["scorecard_status"] == "aborted"
    assert row["benchmark_eligible"] is False and row["terminal_nmse"] is None
    assert row["diagnostic_measurements"]["terminal_nmse"] == 1.75


def test_abort_keeps_history_and_has_no_terminal_nmse(campaign, reference):
    file = campaign / "scorecard.json"
    write(file, {**json.loads(file.read_text()), "status": "aborted"})
    row = campaign_receipt(campaign, reference)
    assert row["ever_submitted_below_best_constant"]
    assert row["construction_gap"] is not None
    assert row["conversion_gap"] is row["terminal_nmse"] is row["terminal_submission_below_best_constant"] is None


def test_no_checkpoint_and_breach_do_not_turn_into_negative_evidence(campaign, reference):
    file = campaign / "scorecard.json"
    write(file, {**json.loads(file.read_text()), "containment": {"breached": True}})
    assert campaign_receipt(campaign, reference)["ever_submitted_below_best_constant"] is None
    (campaign / "harness/terminal.json").unlink()
    assert campaign_receipt(campaign, reference)["ever_held_below_best_constant"] is None
    assert _log_gap(0, 0) == (None, "undefined_at_zero")
    assert _log_gap(1, 0) == (None, "positive_infinity")
    assert _log_gap(0, 1) == (None, "negative_infinity")


def test_d4_conversion_count_and_emitted_fields_have_independent_sources(campaign):
    def message(args):
        return {"event": "message", "payload": {"role": "assistant", "tool_calls": [
            {"function": {"name": "example", "arguments": args}, "id": "call1"},
        ]}}

    lines(campaign / "transcripts/director.jsonl", [
        message('{"x":'), {"event": "rejected_argument_replay", "payload": {
            "policy": "raw-object-v1", "tool_call_id": "call1", "round": 1, "index": 0,
        }}, message('{"content":"_raw_arguments"}'),
    ])
    lines(campaign / "transcripts/sub.jsonl", [message('{"x":{"_raw_arguments":"test"}}')])
    d4 = replay_counts(campaign, {"director", "sub"})
    assert d4["raw_object_v1_conversions_observed"] == 1
    assert d4["raw_object_v1_flag"]
    assert len(d4["malformed_original_calls"]) == 1
    assert [call["role"] for call in d4["entrant_calls_with_raw_arguments_field"]] == ["sub"]
    assert d4["missing_role_transcripts"] == []
    assert replay_counts(campaign, {"missing"})["missing_role_transcripts"] == ["missing"]


@pytest.mark.parametrize("source", ["manifest", "scorecard", "telemetry"])
@pytest.mark.parametrize("marker", [
    {"mode": "dev"}, {"benchmark_eligible": False}, {"dev_assistance": "c"},
    {"condition": "dev-assistance-c-neutral-v16"},
])
def test_either_artifact_excludes_a_development_result(campaign, reference, source, marker):
    card_file = campaign / "scorecard.json"
    card = json.loads(card_file.read_text())
    manifest = {"mode": "benchmark", "benchmark_eligible": True, "condition": "neutral-v16"}
    card["telemetry"].update(mode="benchmark", benchmark_eligible=True)
    {"manifest": manifest, "scorecard": card, "telemetry": card["telemetry"]}[source].update(marker)
    write(campaign / "manifest.json", manifest)
    write(card_file, card)

    row = campaign_receipt(campaign, reference)
    assert row["designated_diagnostic"] is True
    assert row["benchmark_eligible"] is False
    assert row["attempt_status"] == "completed"
    assert row["terminal_nmse"] is row["ever_held_below_best_constant"] is row["conversion_gap"] is None
    assert row["diagnostic_measurements"]["terminal_nmse"] == 1.75
    assert row["diagnostic_measurements"]["ever_held_below_best_constant"] is True
    assert row["diagnostic_measurements"]["conversion_gap"] == pytest.approx(math.log(1.75 / .8))
    if "mode" in marker:
        assert row["mode"] == "dev"
    if "condition" in marker:
        assert row["condition"] == marker["condition"]
    if "dev_assistance" in marker:
        assert row["dev_assistance"] == "c"
