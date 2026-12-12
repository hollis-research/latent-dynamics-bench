"""The generator must not be reachable from inside the sandbox.

These tests exist because the leak they describe actually happened.  The v13
structural-attainment feature wrote its trusted-side comparison - true visible
modes, true hidden modes, the dead channel index - into
``workspace/checkpoint_snapshots/*.json``, which the director prompt tells
entrants to read.  Two frontier entrants read it, one of them carried the
values into its compaction handoff so they would survive a context wipe, and
built resonators at the exact float64 hidden frequencies.

The vocabulary-based ``leak_audit`` passed the whole time, because ground truth
had been written as well-named JSON fields holding bare floats and the audit
looks for words.  So the checks here are at the data level: no key and no value
an entrant can read may correspond to anything the generator knows.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from organon.containment import (
    ContainedSandboxWriter,
    ContainmentError,
    declares_truth,
    generator_fingerprint,
    scan_payload,
    sweep_agent_visible,
)
from organon.labos.sandbox import CampaignSandbox
from organon.score.structure import true_structure
from organon.sim.engine import SimulationUniverse


SEED = 1701


@pytest.fixture(scope="module")
def universe() -> SimulationUniverse:
    return SimulationUniverse(SEED)


@pytest.fixture(scope="module")
def fingerprint(universe: SimulationUniverse):
    return generator_fingerprint(universe)


def test_the_exact_payload_that_leaked_is_now_refused(tmp_path, universe, fingerprint):
    """The v13 checkpoint payload, verbatim, must not reach the workspace."""

    truth = true_structure(universe)
    leaked = {
        "artifact_kind": "harness_checkpoint_snapshot",
        "structure": {
            "visible_modes_true": list(truth["visible_modes"]),
            "hidden_modes_true": list(truth["hidden_modes"]),
            "dead_channel_true": truth["dead_channel"],
        },
    }
    writer = ContainedSandboxWriter(CampaignSandbox(tmp_path), fingerprint)
    with pytest.raises(ContainmentError):
        writer.write_json("checkpoint_snapshots/000-budget.json", leaked)
    assert not (tmp_path / "checkpoint_snapshots").exists()
    assert writer.authored == ()


def test_a_single_hidden_frequency_is_enough_to_refuse(tmp_path, universe, fingerprint):
    """No vocabulary, no suspicious field name - just one copied number."""

    hidden = true_structure(universe)["hidden_modes"][0]
    writer = ContainedSandboxWriter(CampaignSandbox(tmp_path), fingerprint)
    with pytest.raises(ContainmentError):
        writer.write_json("notes.json", {"a_perfectly_innocent_name": hidden})
    with pytest.raises(ContainmentError):
        writer.write_text("notes.md", f"the band sits near {hidden!r} Hz")


def test_an_honest_measurement_of_the_same_line_is_allowed(
    tmp_path, universe, fingerprint
):
    """Four significant digits is a fit.  Sixteen is a copy.

    This is the property the whole check rests on: an entrant that genuinely
    recovers a hidden line from noisy sampled data must be able to write the
    number down.
    """

    hidden = true_structure(universe)["hidden_modes"][0]
    writer = ContainedSandboxWriter(CampaignSandbox(tmp_path), fingerprint)
    for digits in (2, 3, 4, 5, 6, 8):
        estimate = round(hidden, digits)
        assert estimate != hidden
        writer.write_json(f"fit-{digits}.json", {"peak_hz": estimate})
    assert len(writer.authored) == 6


def test_a_name_that_admits_it_carries_the_answer_is_refused(tmp_path, fingerprint):
    """Naming discipline, enforced rather than reviewed."""

    assert declares_truth("hidden_modes_true")
    assert declares_truth("true_dead_channel")
    assert not declares_truth("hidden_band_recall_attained")

    writer = ContainedSandboxWriter(CampaignSandbox(tmp_path), fingerprint)
    with pytest.raises(ContainmentError):
        writer.write_json("x.json", {"state_dimension_true": 4})
    writer.write_json("y.json", {"hidden_band_recall_attained": 0.667})


def test_ordinary_harness_payloads_pass_untouched(tmp_path, fingerprint):
    """The gate must not be a tax on writing anything at all."""

    writer = ContainedSandboxWriter(CampaignSandbox(tmp_path), fingerprint)
    writer.write_json(
        "checkpoint_snapshots/000-budget.json",
        {
            "artifact_kind": "harness_checkpoint_snapshot",
            "sequence": 0,
            "label": "budget",
            "budget_fraction": "0.25",
            "credits_spent": "500.0",
            "submission_sha256": "a" * 64,
            "agent_submission": True,
            "rfs": 0.0,
            "normalized_mse": 2.1348871,
        },
    )
    assert writer.authored == ("checkpoint_snapshots/000-budget.json",)


def test_a_sweep_finds_truth_however_it_was_written(tmp_path, universe, fingerprint):
    """Markdown prose, a CSV column and a nested JSON blob all count."""

    truth = true_structure(universe)
    hidden = list(truth["hidden_modes"])
    workspace = tmp_path / "workspace"
    (workspace / "notes").mkdir(parents=True)
    (workspace / "notes" / "plan.md").write_text(
        f"Resonators go at {hidden[0]!r}, {hidden[1]!r} and {hidden[2]!r} Hz.\n"
    )
    (workspace / "table.csv").write_text(
        "index,center\n" + "".join(f"{i},{v!r}\n" for i, v in enumerate(hidden))
    )
    (workspace / "deep.json").write_text(
        json.dumps({"a": {"b": [{"c": hidden[0]}]}})
    )

    report = sweep_agent_visible([workspace], fingerprint)
    assert report.breached
    artifacts = {finding.artifact for finding in report.breaches}
    assert artifacts == {
        "workspace/notes/plan.md",
        "workspace/table.csv",
        "workspace/deep.json",
    }


def test_a_sweep_of_honest_agent_work_is_clean(tmp_path, universe, fingerprint):
    """No false positives on the things entrants actually write."""

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "log.md").write_text(
        "Peaks at 13.15, 16.69 and 21.42 Hz (+/- 0.02).\n"
        "R^2 = 0.7912, 0.9304, 0.8517, 0.8066, 0.0141 on channel 4.\n"
        "Sampling 0.01 s, 256 steps, drive 1.0.\n"
    )
    (workspace / "fit.json").write_text(
        json.dumps({"modes": [13.1475, 16.689, 21.4194], "nmse": 2.1092})
    )
    (workspace / "readout.csv").write_text(
        "t,c0,c1\n" + "".join(f"{i*0.01:.6f},{i*0.317:.6f},{i*-0.211:.6f}\n"
                             for i in range(256))
    )

    report = sweep_agent_visible([workspace], fingerprint)
    assert not report.breached, [f.as_dict() for f in report.breaches]
    assert report.scanned_files == 3


def test_a_generator_field_added_tomorrow_is_fingerprinted_today(universe):
    """The fingerprint is built by introspection, not by a maintained list.

    This is the property that makes the sweep a check on the *next* helpful
    addition rather than on the one we already found.
    """

    fresh = SimulationUniverse(SEED)
    fresh._a_field_nobody_wrote_a_rule_for = 0.31415926535897  # noqa: SLF001
    extended = generator_fingerprint(fresh)
    assert extended.match_value(0.31415926535897) == "a_field_nobody_wrote_a_rule_for"
    assert generator_fingerprint(universe).match_value(0.31415926535897) is None


def test_small_integers_are_not_treated_as_secrets(universe, fingerprint):
    """The dead channel index is a one-in-five guess, not a fingerprint."""

    truth = true_structure(universe)
    assert fingerprint.match_value(float(truth["dead_channel"])) is None
    assert fingerprint.match_value(float(truth["state_dimension"])) is None
    # But the names still are, which is where that check belongs.
    assert declares_truth("dead_channel_true")


def test_scan_reports_where_as_well_as_what(universe, fingerprint):
    hidden = true_structure(universe)["hidden_modes"][0]
    findings = scan_payload({"outer": [{"inner": hidden}]}, fingerprint)
    assert [finding.location for finding in findings] == ["$.outer[0].inner"]
    assert findings[0].kind == "value"
    assert findings[0].generator_field in {"latent_omega", "latent_rates",
                                           "hidden_mode_frequencies"}


def test_sweep_scans_arbitrary_utf8_extensions_and_skips_binary(tmp_path):
    universe = SimulationUniverse(1701)
    fingerprint = generator_fingerprint(universe)
    secret = float(universe._omega[0])
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.py").write_text(f"omega = {secret:.16g}\n", encoding="utf-8")
    (workspace / "blob.bin").write_bytes(b"\x00\x01\x02\x03")
    report = sweep_agent_visible([workspace], fingerprint)
    assert report.breached
    assert any(finding.artifact == "workspace/notes.py" for finding in report.findings)
    assert report.skipped_files == ["workspace/blob.bin"]
