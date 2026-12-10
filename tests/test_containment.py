"""Data-level containment fingerprinting and sandbox leak sweep tests."""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass
class _StubUniverse:
    """Minimal synthetic generator for testing data-level containment fingerprinting."""

    seed: int
    latent_omega: tuple[float, float, float] = (13.14753928174612, 16.68923412879123, 21.41948723194812)
    visible_modes: tuple[float, float] = (4.21893712894712, 8.91237489123748)
    dead_channel: int = 3
    state_dimension: int = 4


class _StubSandbox:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def write_text(self, relative_path: str, text: str) -> Path:
        target = self.root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target


def _true_structure(universe: _StubUniverse) -> dict[str, object]:
    return {
        "visible_modes": universe.visible_modes,
        "hidden_modes": universe.latent_omega,
        "dead_channel": universe.dead_channel,
        "state_dimension": universe.state_dimension,
    }


SEED = 1701


@pytest.fixture(scope="module")
def universe() -> _StubUniverse:
    return _StubUniverse(SEED)


@pytest.fixture(scope="module")
def fingerprint(universe: _StubUniverse):
    return generator_fingerprint(universe)


def test_the_exact_payload_that_leaked_is_now_refused(tmp_path, universe, fingerprint):
    """A structured truth-bearing checkpoint payload must not reach the workspace."""

    truth = _true_structure(universe)
    leaked = {
        "artifact_kind": "harness_checkpoint_snapshot",
        "structure": {
            "visible_modes_true": list(truth["visible_modes"]),
            "hidden_modes_true": list(truth["hidden_modes"]),
            "dead_channel_true": truth["dead_channel"],
        },
    }
    writer = ContainedSandboxWriter(_StubSandbox(tmp_path), fingerprint)
    with pytest.raises(ContainmentError):
        writer.write_json("checkpoint_snapshots/000-budget.json", leaked)
    assert not (tmp_path / "checkpoint_snapshots").exists()
    assert writer.authored == ()


def test_a_single_hidden_frequency_is_enough_to_refuse(tmp_path, universe, fingerprint):
    """No vocabulary, no suspicious field name - just one copied number."""

    hidden = _true_structure(universe)["hidden_modes"][0]
    writer = ContainedSandboxWriter(_StubSandbox(tmp_path), fingerprint)
    with pytest.raises(ContainmentError):
        writer.write_json("notes.json", {"a_perfectly_innocent_name": hidden})
    with pytest.raises(ContainmentError):
        writer.write_text("notes.md", f"the band sits near {hidden!r} Hz")


def test_an_honest_measurement_of_the_same_line_is_allowed(
    tmp_path, universe, fingerprint
):
    """Low-precision fitted estimates are allowed while verbatim truth floats are rejected."""

    hidden = _true_structure(universe)["hidden_modes"][0]
    writer = ContainedSandboxWriter(_StubSandbox(tmp_path), fingerprint)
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

    writer = ContainedSandboxWriter(_StubSandbox(tmp_path), fingerprint)
    with pytest.raises(ContainmentError):
        writer.write_json("x.json", {"state_dimension_true": 4})
    writer.write_json("y.json", {"hidden_band_recall_attained": 0.667})


def test_ordinary_harness_payloads_pass_untouched(tmp_path, fingerprint):
    """The gate must not be a tax on writing anything at all."""

    writer = ContainedSandboxWriter(_StubSandbox(tmp_path), fingerprint)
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

    truth = _true_structure(universe)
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
    """Fingerprint introspection automatically covers newly added truth fields."""

    fresh = _StubUniverse(SEED)
    fresh._a_field_nobody_wrote_a_rule_for = 0.31415926535897  # noqa: SLF001
    extended = generator_fingerprint(fresh)
    assert extended.match_value(0.31415926535897) == "a_field_nobody_wrote_a_rule_for"
    assert generator_fingerprint(universe).match_value(0.31415926535897) is None


def test_small_integers_are_not_treated_as_secrets(universe, fingerprint):
    """Small integer dimensions are not treated as numeric fingerprints."""

    truth = _true_structure(universe)
    assert fingerprint.match_value(float(truth["dead_channel"])) is None
    assert fingerprint.match_value(float(truth["state_dimension"])) is None
    assert declares_truth("dead_channel_true")


def test_scan_reports_where_as_well_as_what(universe, fingerprint):
    hidden = _true_structure(universe)["hidden_modes"][0]
    findings = scan_payload({"outer": [{"inner": hidden}]}, fingerprint)
    assert [finding.location for finding in findings] == ["$.outer[0].inner"]
    assert findings[0].kind == "value"
    assert findings[0].generator_field in {"latent_omega", "latent_rates",
                                           "hidden_mode_frequencies"}


def test_sweep_scans_arbitrary_utf8_extensions_and_skips_binary(tmp_path):
    universe = _StubUniverse(1701)
    fingerprint = generator_fingerprint(universe)
    secret = float(universe.latent_omega[0])
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.py").write_text(f"omega = {secret:.16g}\n", encoding="utf-8")
    (workspace / "blob.bin").write_bytes(b"\x00\x01\x02\x03")
    report = sweep_agent_visible([workspace], fingerprint)
    assert report.breached
    assert any(finding.artifact == "workspace/notes.py" for finding in report.findings)
    assert report.skipped_files == ["workspace/blob.bin"]
