from __future__ import annotations

import json

from organon.cli import main
from organon.score import (
    COMPOSITION_STRATA,
    composition_information_bound,
    composition_stratum,
    hidden_line_identifiability,
    seeds_by_stratum,
    survey_difficulty,
)
from organon.sim import SimulationUniverse


def test_strata_partition_the_composition_snr_axis() -> None:
    edges = [(low, high) for _name, low, high in COMPOSITION_STRATA]
    for (_low, high), (next_low, _next_high) in zip(edges, edges[1:]):
        assert high == next_low
    assert composition_stratum(edges[0][0] - 0.01) is None
    assert composition_stratum(edges[-1][1] + 0.01) is None
    for name, low, high in COMPOSITION_STRATA:
        assert composition_stratum((low + high) / 2.0) == name


def test_universe_difficulty_is_a_wide_draw_and_is_therefore_measured() -> None:
    """The reason stratification exists rather than seed averaging.

    Composition SNR is not roughly constant across neighbouring seeds - it spans
    more than an order of magnitude - so two entrants handed two seeds are not
    reliably taking the same test.  Averaging over seeds hides that variable
    instead of controlling it, which is why every universe carries a named
    stratum and why universes outside the outer edges are rejected.
    """

    survey = survey_difficulty(1701, 8)
    assert len(survey) == 8
    values = [entry["composition_snr"] for entry in survey]
    assert max(values) > 4.0 * min(values)
    for entry in survey:
        assert entry["stratum"] == composition_stratum(entry["composition_snr"])


def test_the_three_calibration_seeds_span_the_three_strata() -> None:
    """1701, 1702 and 1703 are one universe per difficulty band.

    This is measured rather than arranged, and it explains the score spread the
    ladder shows across those seeds: 1702 has the faintest composition lines and
    is where instrument-free work has the least to go on.
    """

    strata = {
        seed: hidden_line_identifiability(SimulationUniverse(seed)).stratum
        for seed in (1701, 1702, 1703)
    }
    assert set(strata.values()) == {"hard", "medium", "easy"}


def test_seeds_can_be_selected_by_stratum() -> None:
    grouped = seeds_by_stratum(1701, 6)
    assert set(grouped) == {"hard", "medium", "easy", "rejected"}
    total = sum(len(values) for values in grouped.values())
    assert total == 6


def test_the_composition_is_in_the_record_and_localization_is_the_cost() -> None:
    """The measurement that retired the cost clause, kept as a regression.

    The ladder used to require that reading the hidden layer's composition from
    sensors cost at least five times what building an instrument cost.  That
    rested on peak-picking a periodogram, which is one weak estimator.  The
    Cramer-Rao bound over every generator parameter jointly says something
    different and sharper: a design that drives inside the hidden band pins the
    composition from a single pass with orders of magnitude to spare, so there
    is no information barrier and none may be claimed again.

    Driving into the band is worth orders of magnitude, which is the part that
    holds across seeds.  The absolute blind cost is *not* asserted here, because
    it does not hold across seeds: measured, it is 109, 0.42 and 46.9 runs on
    1701, 1702 and 1703, predicted by neither mode count nor the difficulty
    stratum.  That spread is recorded in NOTES.md and is the reason no cost
    claim about localization has shipped.
    """

    universe = SimulationUniverse(1701)
    blind = composition_information_bound(universe, duration=1.5, in_band=False)
    informed = composition_information_bound(universe, duration=1.5, in_band=True)

    assert informed.in_band is True and blind.in_band is False
    assert blind.design_runs == 8 and informed.design_runs == 12
    # One pass of an in-band design over-delivers by orders of magnitude.
    assert informed.records_required < 0.01
    assert blind.records_required > 1_000.0 * informed.records_required


def test_strata_cli_writes_a_survey(tmp_path) -> None:
    output = tmp_path / "survey"
    assert main(["strata", "--seed", "1701", "--count", "3", "--output", str(output)]) == 0
    report = json.loads((output / "difficulty-survey.json").read_text())
    assert report["schema_version"] == "organon.difficulty-survey.v1"
    assert [entry["seed"] for entry in report["universes"]] == [1701, 1702, 1703]
    assert all(entry["stratum"] for entry in report["universes"])
