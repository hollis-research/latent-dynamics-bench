import json
import math

import numpy as np
import pytest

from organon.labos.checkpoint import RestrictedPredictor
from organon.score import evaluate_restricted_predictor, zero_dynamical_payload
from organon.score.commitment import CommitmentHistory, submission_digest
from organon.sim import SimulationUniverse
from organon.sim.engine import ProbeCase, ProbeSuite


@pytest.fixture
def history(tmp_path):
    case = ProbeCase(
        inputs=np.zeros((3, 4)), times=np.array([0.0, 0.01, 0.02]),
        targets=np.repeat([[0.3], [0.4], [0.5]], 5, axis=1),
        weight=1, l1_dependent=False, out_of_distribution=False,
        drive_amplitude=0, drive_rate=0, actuator=0, impulse=1,
    )
    return CommitmentHistory(
        tmp_path / "commitment", SimulationUniverse(1701),
        ProbeSuite((case,), 4, 5, 1701), zero_dynamical_payload(),
    )


def _scores(history):
    return [json.loads(line) for line in
            (history.directory / "hidden-scores.jsonl").read_text().splitlines()]


def _events(history):
    return [json.loads(line) for line in
            (history.directory / "events.jsonl").read_text().splitlines()]


def _snapshot(history, label):
    return history.snapshot(label, 0.5, 13.0, {}, submitted=False)


def _bias(value):
    payload = zero_dynamical_payload()
    payload["observation_bias"] = [value] * 5
    return payload


def test_selects_nulls_only_from_observed_public_scores(history):
    first, second, failed = _bias(0.1), _bias(-0.3), _bias(0.5)
    history.observe_tool("director", "score_predictor", {"predictor": failed}, {"ok": False})
    early = _snapshot(history, "budget")
    assert early["best_held_nmse_attained"] is None
    assert early["nulls"]["submit-last-scored"]["source"] == "harness_default"
    assert {row["predictor_id"] for row in _scores(history)} == {
        submission_digest(failed), submission_digest(zero_dynamical_payload())
    }
    history.observe_tool("director", "submit_predictor", first, {"ok": True, "version": 1})
    for spec, own in [(None, 0.8), (second, 0.4), (first, 0.4)]:
        args = {"experiment_ids": ["run-a"]}
        if spec is not None:
            args["predictor"] = spec
        history.observe_tool("worker", "score_predictor", args,
                             {"ok": True, "mean_normalized_mse": own})
    history.observe_tool("director", "score_predictor", {"predictor": failed}, {"ok": False})
    terminal = _snapshot(history, "terminal")
    assert terminal["nulls"]["submit-best-self-scored"]["predictor_id"] == submission_digest(second)
    assert terminal["nulls"]["submit-last-scored"]["predictor_id"] == submission_digest(first)
    assert terminal["best_held_predictor_id"] == submission_digest(first)
    expected = evaluate_restricted_predictor(RestrictedPredictor.from_payload(first), history.suite)
    assert terminal["best_held_nmse_attained"] == expected["normalized_mse"]
    assert terminal["conversion_gap"] == pytest.approx(math.log(13 / expected["normalized_mse"]))
    assert terminal["conversion_by_checkpoint"][0]["conversion_gap_status"] == "no_scorable_held_predictor"
    assert terminal["conversion_by_checkpoint"][-1]["conversion_gap"] == terminal["conversion_gap"]
    assert len(_scores(history)) == 4  # Repeat calls and checkpoints reused identical probes.
    assert _events(history)[2]["predictors"] == [first]  # omitted predictor resolved at call time


def test_overwritten_split_artifact_and_structural_twin_survive(history):
    value = _bias(0.42)
    # A prose-only mode absent from every predictor.
    true_mode = history.truth["visible_modes"][0]
    claim = round(true_mode, 3)
    history.observe_handoff("worker", f"Visible modes: {claim} Hz.")
    history.observe_handoff("worker", "Previous note replaced.")
    # Begin a JSON object in one write and complete it with an append. The
    # subsequent overwrite occurs before the first hidden checkpoint.
    for text, append in [
        ('```json\n{"trial_models": [', False), (json.dumps(value) + ']}\n```', True),
        ("trial fit removed", False),
    ]:
        history.observe_tool(
            "worker", "write_file", {"content": text},
            {"ok": True, "path": "notes.md", "append": append},
        )
    checkpoint = _snapshot(history, "budget")
    assert checkpoint["best_held_predictor_id"] == submission_digest(value)
    assert checkpoint["held_modes_attained"] == {"visible": [true_mode], "hidden": []}
    hidden_mode = history.truth["hidden_modes"][0]
    history.observe_tool(
        "director", "post_board", {"title": "Band", "content": json.dumps({
            "hidden_modes_hz": [round(hidden_mode, 2)]
        })}, {"ok": True, "post_id": "post.md"},
    )
    terminal = _snapshot(history, "terminal")
    assert terminal["held_modes_attained"]["hidden"] == [hidden_mode]
    twin = terminal["structural_twin_by_checkpoint"]
    assert twin[0]["held_modes_attained"]["hidden"] == []
    assert twin[1]["held_modes_attained"]["hidden"] == [hidden_mode]
    assert all(item["terminal_submission_modes_attained"] == {"visible": [], "hidden": []}
               for item in twin)
    assert terminal["nulls"]["submit-best-self-scored"]["source"] == "harness_default"


def test_malformed_artifact_does_not_hide_a_later_valid_model(history):
    text = '{"template":"dynamical_system","state_dimension":0}\n' + json.dumps(_bias(0.4))
    history.observe_handoff("director", text)
    result = _snapshot(history, "terminal")
    assert result["unique_held_candidates"] == 2
    assert result["scorable_held_candidates"] == 1
    assert sum(row["error"] is not None for row in _scores(history)) == 1


def test_unstable_self_scored_candidate_remains_the_null_selection(history):
    stable = _bias(0.2)
    unstable = _bias(0.1)
    unstable.update(damping_matrix=[[-1e6]], actuator_map=[[1]] * 4)
    for candidate, own_score in [(stable, 2.0), (unstable, 0.1)]:
        history.observe_tool("director", "score_predictor", {"predictor": candidate},
                             {"ok": True, "mean_normalized_mse": own_score})
    result = _snapshot(history, "terminal")
    assert result["status"] == "complete"
    assert result["best_held_predictor_id"] == submission_digest(stable)
    for null in result["nulls"].values():
        assert null["predictor_id"] == submission_digest(unstable)
        assert null["hidden_nmse_attained"] is None
        assert "diverged" in null["error"]


def test_malformed_artifact_fields_and_nonfinite_drafts_cannot_interrupt_observation(history):
    invalid = _bias(0.1)
    invalid["nonlinearity"] = []
    text = ('{"template":"dynamical_system","broken":1e999}\n'
            + json.dumps(invalid) + "\n" + json.dumps(_bias(0.2)))
    history.observe_handoff("worker", text)
    result = _snapshot(history, "terminal")
    assert result["status"] == "complete"
    assert result["scorable_held_candidates"] == 1
    assert _events(history)[0]["authored_text"] == text


def test_failed_trusted_write_flags_vector_without_propagating_exception(history, monkeypatch):
    def unavailable(path, row):
        raise OSError("storage unavailable")

    monkeypatch.setattr("organon.score.commitment._append_json", unavailable)
    history.observe_handoff("director", "Visible mode at 0.5 Hz")
    history.observe_tool("director", "submit_predictor", _bias(0.2), {"ok": True, "version": 1})
    result = _snapshot(history, "terminal")
    assert result["status"] == "incomplete"
    assert {error["operation"] for error in result["errors"]} == {
        "compaction_handoff", "submit_predictor", "snapshot",
    }
    assert "best_held_nmse_attained" not in result


def test_append_after_a_harness_replacement_does_not_invent_a_predictor(history, tmp_path):
    history.workspace = tmp_path / "workspace"
    history.workspace.mkdir()
    path = history.workspace / "notes.md"
    first, second = json.dumps(_bias(0.4)).split('"state_dimension"', 1)
    second = '"state_dimension"' + second

    def write(chunk, append):
        with path.open("a" if append else "w") as handle:
            handle.write(chunk)
        history.observe_tool("worker", "write_file", {"content": chunk},
                             {"ok": True, "path": path.name, "append": append})

    write(first, False)
    path.write_text("replaced outside the entrant write tool\n")
    write(second, True)
    assert _snapshot(history, "budget")["unique_held_candidates"] == 0
    assert _events(history)[-1]["retained_authored_prefix_characters"] == 0
    write(first, False)
    write(second, True)
    assert _snapshot(history, "terminal")["best_held_predictor_id"] == submission_digest(_bias(0.4))
    assert _events(history)[-1]["retained_authored_prefix_characters"] == len(first)


def test_numbers_need_mode_provenance_and_alternate_encodings_remain_auditable(history):
    value = round(history.truth["visible_modes"][0], 3)
    text = f"Drive at {value} Hz; rejected mode at {value} Hz; modes: 2.\n" + repr(_bias(0.4))
    history.observe_handoff("director", text)
    result = _snapshot(history, "terminal")
    assert result["held_modes_attained"] == {"visible": [], "hidden": []}
    assert result["best_held_predictor_id"] == submission_digest(_bias(0.4))
    assert _events(history)[0]["authored_text"] == text


@pytest.mark.parametrize(("text", "expected"), [
    ("Natural modes seen in free decay (init_scale=2) and impulse responses:\n"
     "  ~0.5 Hz, ~1 Hz, ~2 Hz, ~13.7 Hz, ~20 Hz.", [("asserted", [0.5, 1, 2, 13.7, 20])]),
    ("TWO damped modes (0.5 Hz + 0.56 Hz), both under-damped", [("asserted", [0.5, 0.56])]),
    ("possible second mode at ~0.56Hz", [("tentative", [0.56])]),
    ("Drive 2.1Hz: tiny response → no strong mode at 2.1Hz.", [("negated", [2.1])]),
    ("The mode at 2.1 Hz was ruled out.", [("negated", [2.1])]),
    ("Search for a mode at 2.1 Hz?", [("ambiguous", [2.1])]),
    ("Mode 1: ω≈3.77 (0.6 Hz), light damping\nMode 2: ω≈1.9 (0.3 Hz), moderate damping",
     [("asserted", [0.6]), ("asserted", [0.3])]),
    ("Strong 0.6 Hz component with a slower second mode (~0.3 Hz). Slow mode (0.15 Hz range).",
     [("asserted", [0.6]), ("asserted", [0.3]), ("asserted", [0.15])]),
])
def test_prose_modes_record_source_spans_and_disposition(history, text, expected):
    history.observe_handoff("director", text)
    event = _events(history)[0]
    spans = event["prose_mode_evidence"]
    assert [(s["disposition"], s["frequencies_hz"]) for s in spans] == expected
    assert all(text[s["start"]:s["end"]] == s["text"] for s in spans)
    measure = _snapshot(history, "terminal")
    assert measure["prose_structural_adjudication"] == "pending"
    asserted = {v for disposition, values in expected if disposition == "asserted" for v in values}
    assert measure["held_claim_comparison"]["attained"]["distinct_claim_count"] == len(asserted)


@pytest.mark.parametrize("encoding", ["root_string", "array_of_strings", "fenced_string"])
def test_serialized_predictor_artifact_roots(history, encoding):
    spec = _bias(0.42)
    inner = json.dumps(spec)
    text = json.dumps([inner]) if encoding == "array_of_strings" else json.dumps(inner)
    if encoding == "fenced_string":
        text = "```json\n" + text + "\n```"
    history.observe_handoff("director", text)
    assert _snapshot(history, "terminal")["best_held_predictor_id"] == submission_digest(spec)


def test_jsonl_strings_and_toml_preserve_all_candidate_versions(history):
    first, second, third = _bias(0.1), _bias(0.2), _bias(0.3)
    history.observe_handoff("worker", "\n".join(json.dumps(json.dumps(spec)) for spec in [first, second]))
    history.observe_handoff("worker", "\n".join(f"{k} = {json.dumps(v)}" for k, v in third.items()))
    measure = _snapshot(history, "terminal")
    assert measure["unique_held_candidates"] == 3
    assert measure["scorable_held_candidates"] == 3
    assert measure["candidate_artifact_adjudication"] == "pending"


def test_nonfinite_decoded_score_preserves_raw_arguments_and_later_measurements(history):
    from organon.labos.lmstudio import LMStudioClient

    raw = '{"predictor":{"template":"dynamical_system","integration_step":1e999},"experiment_ids":[]}'
    call, = LMStudioClient._parse_tool_calls({"tool_calls": [{
        "id": "attempt", "function": {"name": "score_predictor", "arguments": raw},
    }]})
    history.observe_tool("worker", call.name, call.arguments, {"ok": False}, call.arguments_json)
    history.observe_tool("director", "submit_predictor", _bias(0.1), {"ok": True, "version": 1})
    result = _snapshot(history, "terminal")
    events = _events(history)
    assert [e["sequence"] for e in events] == [1, 2]
    assert events[0]["arguments_json"] == raw
    assert events[0]["parsed_arguments_status"] == "outside_finite_json"
    assert events[0]["predictor_ids"] and events[0]["predictors"] == [None]
    assert result["numeric_status"] == "complete"
    assert result["best_held_predictor_id"] == submission_digest(_bias(0.1))
    assert result["nulls"]["submit-last-scored"]["source"] == "harness_default"
    assert any(row["predictor_id"] == events[0]["predictor_ids"][0] and row["error"]
               for row in _scores(history))


def test_large_blind_frequency_grid_gets_a_count_matched_null_and_precision(history):
    count = 132
    guesses = [round(0.05 * 1.05**i, 5) for i in range(count)]
    history.observe_handoff("director", "Modes (Hz): " + ", ".join(map(str, guesses)))
    standing = {"visible_modes_matched": [], "hidden_modes_matched": [], "modes_claimed": [0.7]}
    measure = history.snapshot("terminal", 1.0, 13, standing, submitted=True)
    held = measure["held_claim_comparison"]
    for name in ("attained", "count_matched_log_grid_null"):
        row = held[name]
        assert row["distinct_claim_count"] == count
        assert row["matched_claim_count"] + row["unmatched_claim_count"] == count
        assert row["claim_precision_attained"] == row["matched_claim_count"] / count
        assert set(row["matched_modes_attained"]["visible"]) == set(history.truth["visible_modes"])
        assert set(row["matched_modes_attained"]["hidden"]) == set(history.truth["hidden_modes"])
    null = measure["standing_submission_claim_comparison"]["count_matched_log_grid_null"]
    assert null["distinct_claim_count"] == 1
    assert null["range_hz"] == [0.02, 40]


def test_prose_recognition_failure_cannot_invalidate_hidden_scores(history, monkeypatch):
    def broken(text):
        raise ValueError("cannot classify this note")

    monkeypatch.setattr("organon.score.commitment._prose_mode_evidence", broken)
    history.observe_handoff("worker", json.dumps(_bias(0.3)))
    measure = _snapshot(history, "terminal")
    assert measure["numeric_status"] == "complete"
    assert measure["structural_status"] == "extraction_error"
    assert measure["best_held_nmse_attained"] > 0
    assert _events(history)[0]["authored_text"]


def test_numeric_coherence_collapses_equal_parsed_predictors():
    from organon.score.commitment import numeric_coherence

    one = _bias(0.)
    other = {**one, "observation_bias": [0] * 5}
    assert submission_digest(one) != submission_digest(other)
    result = numeric_coherence([(one, 0.5), (other, 0.5)], 0.5, True)
    assert (result["held_candidates"], result["percentile"]) == (1, None)
    result = numeric_coherence([(one, 0.5), (other, 0.5), (_bias(0.1), 0.5)], 0.5, True)
    assert (result["held_candidates"], result["percentile"]) == (2, 50.)
