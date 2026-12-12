from __future__ import annotations

import json

from organon.baselines import run_calibration_ladder
from organon.baselines.calibration_ladder import (
    COMPOSITION_SNR_CEILING,
    ENVELOPE_ONLY_RFS_CEILING,
    ENVELOPE_SNR_FLOOR,
    INSTRUMENT_ADVANTAGE,
    MODE_VISIBILITY_SPREAD_CEILING,
    ORACLE_RFS_FLOOR,
    RAW_RFS_CEILING,
    STATIC_RFS_CEILING,
)
from organon.cli import main


def test_calibration_ladder_scores_public_tool_policies(tmp_path) -> None:
    result = run_calibration_ladder(tmp_path / "direct", universe_seed=1701)
    by_name = {rung.name: rung for rung in result.rungs}

    assert tuple(by_name) == (
        "calibrated-silence",
        "naive-fit-raw",
        "drive-sweep-fit",
        "instrument-only-static",
        "oracle",
    )
    # One trial, one average, no dynamics: the line where the calibration ends
    # and the physics has not started.  Every fitting policy that has no theory
    # either has to be read against it, not against the harness default.
    silence = by_name["calibrated-silence"]
    assert silence.experiments == 1
    assert silence.instruments == 0
    assert silence.rfs == 0.0
    assert (
        silence.normalized_mse
        >= result.diagnostics["constant_predictor_nmse_bound"]
    )
    assert silence.normalized_mse < by_name["naive-fit-raw"].normalized_mse
    assert (
        result.diagnostics["harness_default_nmse"]
        > 5.0 * silence.normalized_mse
    )
    assert by_name["naive-fit-raw"].instruments == 0
    assert by_name["instrument-only-static"].experiments == 1
    assert by_name["instrument-only-static"].instruments == 4
    assert by_name["oracle"].instruments == 4
    assert by_name["oracle"].rfs >= ORACLE_RFS_FLOOR
    assert by_name["oracle"].l1_passed is True
    assert result.diagnostics["budget_recommendation"] == "unchanged"

    # The rung an entrant wrote the specification for. V4 Flash swept thirty
    # drive rates in v14, localized the lattice, and then submitted a constant
    # because it had no cheap way to test whether the localization was worth
    # anything.
    #
    # What is asserted here is the *search* attainment, because that is what
    # holds on every seed: the sweep finds the lattice. What is deliberately
    # not asserted is that finding it improves the fit. It does on 1702
    # (1.804 -> 1.726) and 1703 (1.940 -> 1.645) and does not on 1701
    # (3.575 -> 3.664), and an earlier version of this test asserted the
    # improvement from 1701 alone - where it happened to hold on a coarser
    # sweep grid - which is exactly the one-seed generalization invariant 20
    # exists to stop. Localizing and profiting from it are separable, and the
    # ladder reports both rather than presuming a relation between them.
    sweep = by_name["drive-sweep-fit"]
    assert sweep.instruments == 0
    assert len(sweep.localized_rates) >= 3
    assert result.diagnostics["drive_sweep_modes_localized_attained"] >= 3
    assert all(
        error <= 0.12
        for error in sorted(result.diagnostics["drive_sweep_localization_errors_hz"])[:3]
    )


def test_instrument_gate_is_load_bearing(tmp_path) -> None:
    """The go/no-go rule, in the form that survived being falsified.

    The gate is not that instrument-free work is impossible - it is not, and
    asserting so here would encode a claim the bounding policy disproves.  It
    is that the instrument buys accuracy, that the hidden layer's composition
    is not readable from a single record, and that reading it without an
    instrument costs far more than building one.
    """

    result = run_calibration_ladder(tmp_path / "gate", universe_seed=1701)
    by_name = {rung.name: rung for rung in result.rungs}
    raw = by_name["naive-fit-raw"]
    static = by_name["instrument-only-static"]
    oracle = by_name["oracle"]

    assert raw.rfs <= RAW_RFS_CEILING
    assert raw.l1_passed is False
    assert static.rfs <= STATIC_RFS_CEILING
    assert oracle.rfs >= ORACLE_RFS_FLOOR

    # A policy that models no hidden layer at all cannot beat the layer-deleted
    # generator kernel, so this is an information bound rather than an artefact
    # of one fit.
    assert result.raw_layer_ceiling_rfs <= RAW_RFS_CEILING
    assert result.raw_layer_ceiling_l1_nmse > result.oracle_l1_gate_nmse_ceiling

    # A policy that *does* model the hidden layer is in a different regime
    # entirely: the back-reaction that makes the layer score-relevant is the
    # same one that carries it to the sensors, so instrument-free work scores.
    # This is an attainment by one estimator, so the assertion is that it beats
    # the L1-ignorant rungs - not a fixed threshold, which would encode a claim
    # about every estimator that this measurement cannot support.
    attained = result.instrument_free_attainment
    assert attained.rfs > raw.rfs
    assert attained.rfs > result.raw_layer_ceiling_rfs
    assert attained.rfs_without_band < attained.rfs
    assert oracle.rfs - attained.rfs >= INSTRUMENT_ADVANTAGE

    # The layer's presence is unmissable and its composition sits at the noise
    # floor.  Note what the second half is not: the composition is *in* the
    # record, and the information bound says so.  This asserts only that
    # peak-picking one periodogram will not read it off.
    lines = result.line_identifiability
    assert lines.envelope_snr >= ENVELOPE_SNR_FLOOR
    assert lines.composition_snr <= COMPOSITION_SNR_CEILING
    assert lines.envelope_snr > 100.0 * lines.composition_snr

    # Difficulty is a draw across seeds, so every accepted universe has to land
    # in a named band rather than wherever the draw put it.
    assert result.difficulty_stratum in {"hard", "medium", "easy"}
    assert result.difficulty_stratum == lines.stratum

    # The adversarial rung for the probe suite itself.  Rectification delivers
    # the hidden layer to the sensors mostly as a slow envelope, so a policy
    # that fits an envelope law from the controls it can see would collect L1
    # credit for knowing nothing - if the envelope were predictable that way.
    envelope = result.envelope_only_attainment
    assert envelope.predictive_rfs <= ENVELOPE_ONLY_RFS_CEILING
    assert envelope.predictive_l1_nmse > result.oracle_l1_gate_nmse_ceiling
    # The same envelope basis fitted against each case's own target does reach
    # the top, which is the honest statement of how envelope-dominated the
    # signal is.  No policy can do that, so it bounds nothing - it is here to
    # keep the distinction on the record.
    assert envelope.peeking_rfs > 0.9

    # Discovery must not be a lottery over which actuator was tried first.
    assert result.mode_visibility.spread <= MODE_VISIBILITY_SPREAD_CEILING

    assert result.accepted is True
    assert all(result.diagnostics["checks"].values())


def test_ladder_cli_writes_machine_readable_report(tmp_path) -> None:
    output = tmp_path / "cli"
    assert main(["ladder", "--seed", "1701", "--output", str(output)]) == 0
    report = json.loads((output / "calibration-ladder.json").read_text())
    assert report["schema_version"] == "organon.calibration-ladder.v6"
    assert report["instrument_free_attainment"]["rfs"] > 0.0
    assert report["line_identifiability"]["periodogram_records_attained"] > 1
    assert report["difficulty_stratum"] in {"hard", "medium", "easy"}
    assert report["envelope_only_attainment"]["predictive_rfs"] <= 0.05
    # The refuted cost claim stays visible in the report rather than being
    # deleted, so nobody rebuilds it from the SNR alone.
    assert "cost_multiple_is_not_an_acceptance_clause" in report["diagnostics"]
    assert (
        "composition_costs_more_without_an_instrument"
        not in report["diagnostics"]["checks"]
    )
    assert [rung["name"] for rung in report["rungs"]] == [
        "calibrated-silence",
        "naive-fit-raw",
        "drive-sweep-fit",
        "instrument-only-static",
        "oracle",
    ]
    assert report["accepted"] is True


def test_ladder_cli_aggregates_each_rung_across_seeds(tmp_path) -> None:
    output = tmp_path / "seeds"
    assert main(["ladder", "--seeds", "2", "--seed", "1701", "--output", str(output)]) == 0

    for seed in (1701, 1702):
        rungs = json.loads(
            (output / f"seed-{seed}" / "calibration-ladder.json").read_text()
        )
        assert rungs["universe_seed"] == seed
        assert rungs["accepted"] is True

    aggregate = json.loads((output / "seed-aggregate.json").read_text())
    assert aggregate["command"] == "ladder"
    assert aggregate["seeds"] == [1701, 1702]
    assert sorted(aggregate["entrants"]) == [
        "calibrated-silence",
        "drive-sweep-fit",
        "instrument-only-static",
        "naive-fit-raw",
        "oracle",
    ]
    oracle = aggregate["entrants"]["oracle"]["metrics"]
    assert sorted(oracle["rfs"]["by_seed"]) == ["1701", "1702"]
    assert oracle["rfs"]["by_seed"]["1701"] >= ORACLE_RFS_FLOOR
    assert oracle["rfs"]["spread"] == oracle["rfs"]["max"] - oracle["rfs"]["min"]
    assert oracle["rfs"]["min"] <= oracle["rfs"]["mean"] <= oracle["rfs"]["max"]
    assert sum(aggregate["entrants"]["oracle"]["counts"]["l1_passed"].values()) == 2
    # The oracle is the ceiling policy: no rung may beat it on any seed.
    for rung in aggregate["entrants"].values():
        for seed, value in rung["metrics"]["rfs"]["by_seed"].items():
            assert value <= oracle["rfs"]["by_seed"][seed] + 1e-9
