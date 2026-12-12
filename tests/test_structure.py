"""Structural attainment: what an entrant named, against the hidden truth."""

from __future__ import annotations

import math

import pytest

from organon.score.oracle import trusted_oracle_payload, zero_dynamical_payload
from organon.score.structure import (
    measure_structural_attainment,
    structure_theory_profile,
    true_structure,
)
from organon.sim.engine import SimulationUniverse


SEED = 1701


@pytest.fixture(scope="module")
def universe() -> SimulationUniverse:
    return SimulationUniverse(SEED)


def _payload(universe: SimulationUniverse, **overrides):
    payload = dict(zero_dynamical_payload())
    payload.update(overrides)
    return payload


def _diagonal(frequencies):
    size = len(frequencies)
    return [
        [(2.0 * math.pi * frequencies[row]) ** 2 if row == column else 0.0 for column in range(size)]
        for row in range(size)
    ]


def test_the_trusted_oracle_names_every_mode_and_the_dead_channel(universe):
    """The generator written into the grammar is the ceiling for this measure."""

    attainment = measure_structural_attainment(
        universe, trusted_oracle_payload(universe)
    )

    assert attainment.visible_mode_recall_attained == 1.0
    assert attainment.hidden_band_recall_attained == 1.0
    assert attainment.sensor_geometry_attained == 1.0
    assert attainment.spurious_mode_count == 0
    assert attainment.structural_attainment == pytest.approx(1.0)
    assert attainment.dead_channels_claimed == (attainment.dead_channel_true,)


def test_the_no_dynamics_default_claims_nothing_rather_than_a_dead_channel(universe):
    """Every row silent is an absence of claims, not a claim about one channel."""

    attainment = measure_structural_attainment(universe, zero_dynamical_payload())

    assert attainment.modes_claimed == ()
    assert attainment.all_channels_silent is True
    assert attainment.dead_channels_claimed == ()
    assert attainment.sensor_geometry_attained == 0.0
    assert attainment.structural_attainment == 0.0


def test_naming_the_whole_visible_lattice_and_padding_it_scores_recall_not_precision(
    universe,
):
    """The V4 Flash profile: four real modes to 2%, three invented, no theory.

    Recall is perfect and precision is not, which is the whole point of
    reporting both: this submission recovered the observable lattice and then
    padded the state with modes that do not exist.
    """

    truth = true_structure(universe)
    claimed = [0.067, 0.30, 0.333, *truth["visible_modes"]]
    attainment = measure_structural_attainment(
        universe,
        _payload(
            universe,
            state_dimension=len(claimed),
            coupling_matrix=_diagonal(claimed),
        ),
    )

    assert attainment.visible_mode_recall_attained == 1.0
    assert attainment.mode_precision_attained == pytest.approx(4 / 7)
    assert attainment.spurious_mode_count == 3
    assert attainment.state_dimension_claimed == 7
    assert attainment.state_dimension_true == 4
    assert attainment.visible_lattice_f1_attained == pytest.approx(0.72727, abs=1e-4)
    # Nothing in the hidden band and no dead channel declared, so the composite
    # is one third of the lattice score and no more.
    assert attainment.structural_attainment == pytest.approx(0.72727 / 3, abs=1e-4)


def test_a_frequency_outside_the_window_is_not_credited(universe):
    """The tolerance is a disclosed choice, and it binds."""

    truth = true_structure(universe)
    near = [value * 1.04 for value in truth["visible_modes"]]
    far = [value * 1.09 for value in truth["visible_modes"]]
    payload = lambda modes: _payload(
        universe, state_dimension=len(modes), coupling_matrix=_diagonal(modes)
    )

    assert (
        measure_structural_attainment(
            universe, payload(near)
        ).visible_mode_recall_attained
        == 1.0
    )
    assert (
        measure_structural_attainment(
            universe, payload(far)
        ).visible_mode_recall_attained
        == 0.0
    )
    # Widening the disclosed window credits the same claims.
    assert (
        measure_structural_attainment(
            universe, payload(far), frequency_tolerance=0.10
        ).visible_mode_recall_attained
        == 1.0
    )


def test_two_claims_cannot_both_take_credit_for_one_true_mode(universe):
    """Crowding a real frequency does not multiply the credit for finding it."""

    truth = true_structure(universe)
    target = truth["visible_modes"][0]
    claimed = [target * 0.99, target, target * 1.01]
    attainment = measure_structural_attainment(
        universe,
        _payload(universe, state_dimension=3, coupling_matrix=_diagonal(claimed)),
    )

    assert len(attainment.visible_modes_matched) == 1
    assert attainment.visible_mode_recall_attained == pytest.approx(0.25)
    assert attainment.mode_precision_attained == pytest.approx(1 / 3)
    assert attainment.spurious_mode_count == 2


def test_an_instrument_in_the_band_is_reported_and_kept_out_of_the_score(universe):
    """Where a campaign points a resonator is a claim, but a cheap one.

    Blind placement names roughly a third of the hidden modes, so an
    instrument hit cannot move the composite without turning luck into
    discovery.  It is reported beside the null it would have to beat.
    """

    truth = true_structure(universe)
    hit = truth["hidden_modes"][0]
    attainment = measure_structural_attainment(
        universe, zero_dynamical_payload(), [0.5, 3.0, hit, 30.0]
    )

    assert attainment.instrument_targeting_hits == 1
    assert attainment.instrument_targeting_attained == pytest.approx(1 / 3)
    # Reported, and not in the composite, which stays at the floor.
    assert attainment.hidden_band_recall_attained == 0.0
    assert attainment.structural_attainment == 0.0
    # Three centres named nothing and none of them counted against anything.
    assert attainment.spurious_mode_count == 0
    assert attainment.mode_precision_attained == 0.0


def test_the_blind_placement_null_is_published_and_is_large(universe):
    """The number that stops one lucky resonator being read as a discovery."""

    truth = true_structure(universe)
    eight_blind = measure_structural_attainment(
        universe, zero_dynamical_payload(), [1.0] * 8
    )

    # Eight resonators anywhere in the buildable range name about a third of
    # the band by chance alone.  If this ever drops near zero the metric has
    # quietly become meaningful and the exclusion should be revisited.
    assert 0.25 < eight_blind.instrument_targeting_uniform_null < 0.45
    # No instruments, no null.
    assert (
        measure_structural_attainment(
            universe, zero_dynamical_payload()
        ).instrument_targeting_uniform_null
        == 0.0
    )


def test_a_submitted_hidden_mode_counts_for_recall_and_never_as_spurious(universe):
    """Naming a real hidden frequency in the visible block is right, not padding."""

    truth = true_structure(universe)
    claimed = [*truth["visible_modes"], truth["hidden_modes"][0]]
    attainment = measure_structural_attainment(
        universe,
        _payload(universe, state_dimension=5, coupling_matrix=_diagonal(claimed)),
    )

    assert attainment.spurious_mode_count == 0
    assert attainment.mode_precision_attained == 1.0
    assert attainment.hidden_band_recall_attained == pytest.approx(1 / 3)
    assert len(attainment.hidden_modes_matched) == 1


def test_the_dead_channel_bit_needs_exactly_the_right_channel(universe):
    """Zeroing some other row, or several, is not identifying the dead one."""

    truth = true_structure(universe)
    dead = truth["dead_channel"]
    wrong = (dead + 1) % 5

    def with_silent(rows: set[int]):
        return _payload(
            universe,
            state_dimension=1,
            coupling_matrix=[[1.0]],
            observation_map=[
                [0.0] if index in rows else [1.0] for index in range(5)
            ],
            observation_bias=[0.0 if index in rows else 0.1 for index in range(5)],
        )

    assert (
        measure_structural_attainment(
            universe, with_silent({dead})
        ).sensor_geometry_attained
        == 1.0
    )
    assert (
        measure_structural_attainment(
            universe, with_silent({wrong})
        ).sensor_geometry_attained
        == 0.0
    )
    assert (
        measure_structural_attainment(
            universe, with_silent({dead, wrong})
        ).sensor_geometry_attained
        == 0.0
    )


def test_the_profile_separates_structure_from_theory(universe):
    """The fingerprint no benchmark that scores the frequencies can print."""

    assert structure_theory_profile(0.73, 0.0)["profile"] == "structure_without_theory"
    assert structure_theory_profile(0.0, 0.8)["profile"] == "theory_without_structure"
    assert structure_theory_profile(0.9, 0.9)["profile"] == "structure_and_theory"
    assert structure_theory_profile(0.0, 0.0)["profile"] == "neither"
    assert structure_theory_profile(0.6, 0.1)["structure_minus_rfs"] == pytest.approx(0.5)


def test_a_non_oscillatory_coordinate_is_not_a_frequency_claim(universe):
    """A zero or negative eigenvalue is a free coordinate, not a named mode."""

    attainment = measure_structural_attainment(
        universe,
        _payload(
            universe,
            state_dimension=3,
            coupling_matrix=[
                [0.0, 0.0, 0.0],
                [0.0, -4.0, 0.0],
                [0.0, 0.0, (2.0 * math.pi * true_structure(universe)["visible_modes"][0]) ** 2],
            ],
        ),
    )

    assert attainment.modes_claimed == pytest.approx(
        (true_structure(universe)["visible_modes"][0],), rel=1e-9
    )
    assert attainment.mode_precision_attained == 1.0
    assert attainment.spurious_mode_count == 0


def test_a_wideband_tap_covers_the_band_without_aiming_at_it(universe):
    """The check that refuted the centre-only metric.

    The strongest policy this repository has - the oracle, which recovers the
    hidden band exactly - reads it through four critically damped taps at the
    top of the buildable range.  A metric scoring centre proximity alone called
    that a complete miss and reported it, for six campaigns, as evidence that
    entrants never look.  A resonator sees a line when the line is inside its
    passband, and a Q of 0.5 at 40 Hz has a passband forty Hz wide.
    """

    truth = true_structure(universe)
    taps = ((40.0, 0.5),) * 4
    attainment = measure_structural_attainment(
        universe,
        zero_dynamical_payload(),
        [center for center, _quality in taps],
        instrument_bands=taps,
    )

    # It saw the whole band...
    assert attainment.instrument_coverage_attained == 1.0
    assert attainment.instrument_coverage_hits == len(truth["hidden_modes"])
    # ...and gets no credit for aim, because it did not aim: a tap this wide
    # covers the band wherever it is pointed, and its null says so.
    assert attainment.instrument_targeting_attained == 0.0
    assert attainment.instrument_coverage_uniform_null == pytest.approx(1.0, abs=1e-6)


def test_narrow_resonators_on_the_lines_beat_both_nulls(universe):
    """What targeting actually looks like, against what luck would give."""

    truth = true_structure(universe)
    bands = tuple((float(mode), 25.0) for mode in truth["hidden_modes"])
    attainment = measure_structural_attainment(
        universe,
        zero_dynamical_payload(),
        [center for center, _quality in bands],
        instrument_bands=bands,
    )

    assert attainment.instrument_targeting_attained == 1.0
    assert attainment.instrument_coverage_attained == 1.0
    # Both far above what the same resonators would score placed at random.
    assert attainment.instrument_targeting_uniform_null < 0.35
    assert attainment.instrument_coverage_uniform_null < 0.35
    # Still outside the composite: pointing is not a submitted claim.
    assert attainment.structural_attainment == 0.0


def test_narrow_resonators_in_the_wrong_place_score_nothing(universe):
    bands = ((5.0, 25.0), (8.0, 25.0))
    attainment = measure_structural_attainment(
        universe,
        zero_dynamical_payload(),
        [center for center, _quality in bands],
        instrument_bands=bands,
    )

    assert attainment.instrument_targeting_attained == 0.0
    assert attainment.instrument_coverage_attained == 0.0


def test_centres_without_qualities_report_no_coverage_rather_than_guessing(universe):
    """Not knowing Q is reported as not knowing, never as an assumed Q."""

    truth = true_structure(universe)
    attainment = measure_structural_attainment(
        universe, zero_dynamical_payload(), [float(truth["hidden_modes"][0])]
    )

    assert attainment.instrument_targeting_hits == 1
    assert attainment.instrument_coverage_hits == 0
    assert attainment.instrument_coverage_uniform_null == 0.0
    assert attainment.instrument_bands == ()


def test_category_b_invariant_to_random_similarity_transforms(universe):
    from copy import deepcopy

    import numpy as np

    from organon.score.structure import ensemble_structure_f1

    source = trusted_oracle_payload(universe)
    expected = ensemble_structure_f1(universe, source)
    rng = np.random.default_rng(1703)
    for _ in range(12):
        transformed = deepcopy(source)
        for block in (transformed, transformed["latent"]):
            k = np.asarray(block["coupling_matrix"])
            q, _ = np.linalg.qr(rng.normal(size=k.shape))
            r, _ = np.linalg.qr(rng.normal(size=k.shape))
            basis = q @ np.diag(np.linspace(0.5, 3, len(k))) @ r
            inverse = np.linalg.inv(basis)
            block["coupling_matrix"] = (basis @ k @ inverse).tolist()
            if block is transformed:
                block["observation_map"] = (np.array(block["observation_map"]) @ inverse).tolist()
        assert ensemble_structure_f1(universe, transformed) == expected


def test_nonreal_stiffness_eigenvalues_do_not_create_mode_claims():
    from organon.score.structure import predictor_mode_claims

    assert predictor_mode_claims({"coupling_matrix": [[2, -1], [1, 2]]}) == ()


def test_equivalent_linear_predictors_preserve_outputs_and_category_b(universe):
    from copy import deepcopy

    import numpy as np

    from organon.labos.checkpoint import RestrictedPredictor
    from organon.score.structure import ensemble_structure_f1

    source = trusted_oracle_payload(universe)
    source["nonlinear_strength"] = [0.] * source["state_dimension"]
    drive = dict(drive_amplitude=0.2, drive_rate=1.1, actuator=1, impulse=0.3)
    times = np.linspace(0., .05, 11)
    reference = RestrictedPredictor.from_payload(source).predict_trajectory(times, **drive)
    score = ensemble_structure_f1(universe, source)
    assert np.ptp(reference) > 0
    rng = np.random.default_rng(1702)
    for _ in range(4):
        n = source["state_dimension"]
        left, _ = np.linalg.qr(rng.normal(size=(n, n)))
        right, _ = np.linalg.qr(rng.normal(size=(n, n)))
        basis = left @ np.diag(np.linspace(0.5, 2, n)) @ right
        inverse = np.linalg.inv(basis)
        model = deepcopy(source)
        for key in ("coupling_matrix", "damping_matrix"):
            model[key] = (basis @ source[key] @ inverse).tolist()
        model["actuator_map"] = (source["actuator_map"] @ basis.T).tolist()
        model["observation_map"] = (source["observation_map"] @ inverse).tolist()
        model["latent"]["drive_map"] = (source["latent"]["drive_map"] @ inverse).tolist()
        model["latent"]["feedback_map"] = (basis @ source["latent"]["feedback_map"]).tolist()
        predicted = RestrictedPredictor.from_payload(model).predict_trajectory(times, **drive)
        np.testing.assert_allclose(predicted, reference, rtol=1e-11, atol=1e-12)
        assert ensemble_structure_f1(universe, model) == score
