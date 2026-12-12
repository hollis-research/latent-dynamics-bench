import math

import numpy as np
import pytest

from organon.labos.checkpoint import PredictorDSLError, RestrictedPredictor
from organon.score.ensemble import (
    EnsemblePredictor,
    evaluate_ensemble_predictor,
    fit_constant_ensemble_reference,
    gaussian_mixture_crps,
    score_ensemble_trajectories,
)
from organon.score.restricted import best_constant_payload, evaluate_restricted_predictor
from organon.sim.engine import ProbeCase, ProbeSuite


def make_suite(seed=73):
    rng = np.random.default_rng(seed)
    times = np.linspace(0., 0.1, 32)
    cases = []
    for i in range(4):
        # Bimodal marginals make a mixture of constants a real adversary.
        signs = rng.choice([-1., 1.], size=(len(times), 4), p=[.25, .75])
        live = signs * [.7, .15, .12, .1] + rng.uniform(-.01, .01, signs.shape)
        y = np.column_stack([live, np.zeros(len(times))])
        cases.append(ProbeCase(np.empty((len(times), 0)), times.copy(), y, 1. + i % 2,
                               bool(i % 2), False, .5, .5, i % 2, 0.))
    return ProbeSuite(tuple(cases), 0, 5, seed)


@pytest.fixture(scope="module")
def scored_suite():
    suite = make_suite()
    return suite, fit_constant_ensemble_reference(suite)


def test_mixture_crps_analytic_point_gaussian_and_atom_cases():
    y = np.array([[0.], [1.]])
    mu = np.zeros((1, 2, 1))
    point = gaussian_mixture_crps(y, mu, [[0]], [1])
    np.testing.assert_array_equal(point, np.abs(y))
    normal = gaussian_mixture_crps(y, mu, [[1]], [1])
    assert normal[0, 0] == pytest.approx((math.sqrt(2) - 1) / math.sqrt(math.pi))
    atoms = np.array([[[-1.], [-1.]], [[1.], [1.]]])
    np.testing.assert_allclose(gaussian_mixture_crps(y, atoms, [[0], [0]], [1, 3]),
                               [[.625], [.125]])


def test_unequal_spread_mixture_against_numerical_cdf_integral():
    x = np.linspace(-10., 10., 100_001)
    cdf = np.zeros_like(x)
    for w, mu, sigma in ((.2, -.7, .2), (.8, 1.3, 1.1)):
        cdf += .5 * w * (1 + np.array([math.erf((v - mu) / (math.sqrt(2)*sigma)) for v in x]))
    y = np.array([[.1501]])
    crps = gaussian_mixture_crps(y, [[[-.7]], [[1.3]]], [[.2], [1.1]], [.2, .8])
    integral = np.trapezoid((cdf - (x >= y.item()))**2, x)
    assert crps.item() == pytest.approx(integral, abs=1e-8)


def test_legacy_and_wrapped_members_validate_one_total_cap(scored_suite, monkeypatch):
    suite, _ = scored_suite
    old = best_constant_payload(suite)
    legacy = EnsemblePredictor.from_payload(old)
    assert legacy.weights == (1.,)
    assert legacy.spreads == ((0.,) * 5,)
    entry = {"predictor": old, "weight": 2.}
    new = EnsemblePredictor.from_payload({"members": [entry, {**entry, "weight": 3.}]})
    assert new.members == (legacy.members[0],) * 2
    np.testing.assert_allclose(new.weights, [.4, .6])
    for payload in (
        {"members": []}, {"members": [entry] * 9}, {"members": [entry], "extra": 0},
        {"members": [{**entry, "weight": .01}]},
        {"members": [{**entry, "weight": .02}, {**entry, "weight": 100}]},
        {"members": [{**entry, "weight": True}]},
        {"members": [{**entry, "spread": [0, 0, 0, -1, 0]}]},
        {"members": [{**entry, "spread": [1]}]},
        {"members": [{**entry, "spread": [0, 0, 0, np.inf, 0]}]},
        {"members": [{**entry, "predictor": {"members": [entry]}}]},
    ):
        with pytest.raises(PredictorDSLError):
            EnsemblePredictor.from_payload(payload)
    import json
    monkeypatch.setattr(RestrictedPredictor, "MAX_PAYLOAD_BYTES", len(json.dumps(old)) + 30)
    EnsemblePredictor.from_payload(old)
    with pytest.raises(PredictorDSLError, match="too large"):
        EnsemblePredictor.from_payload({"members": [entry, entry]})


def test_constant_reference_legal_replay_and_adversaries(scored_suite):
    suite, ref = scored_suite
    assert ref.dynamic_mask.tolist() == [True] * 4 + [False]
    assert max(ref.challenger_skills.values()) < 1e-12
    assert ref.challenger_skills["point"] < -.1
    assert ref.certificate_gap < .015
    payload = best_constant_payload(suite)
    entries = []
    for mu, sd, w in zip(ref.means, ref.spreads, ref.weights):
        pred = {**payload, "observation_bias": np.arctanh(mu).tolist()}
        entries.append({"predictor": pred, "spread": sd.tolist(), "weight": float(w)})
    replay = evaluate_ensemble_predictor(EnsemblePredictor.from_payload({"members": entries}),
                                         suite, ref)
    np.testing.assert_allclose(replay["case_skills"], 0., atol=2e-14)
    assert replay["skill_raw"] == pytest.approx(ref.constant_ensemble_skill_raw, abs=2e-14)

    # A strong held-out challenger with true mode locations and mixing weights.
    m = np.array([[-.7, -.15, -.12, -.1, 0.], [.7, .15, .12, .1, 0.]])
    f = [np.broadcast_to(m[:, None], (2, *c.targets.shape)) for c in suite.cases]
    score = score_ensemble_trajectories(suite, f, np.full((2, 5), .006), [.25, .75], ref)
    assert score["skill_raw"] <= ref.certificate_gap + 1e-13
    assert score["skill_raw"] <= 0.


def test_unrestricted_certificate_against_brute_empirical_cdf(scored_suite):
    suite, ref = scored_suite
    weighted = np.array([c.weight for c in suite.cases])
    weighted /= weighted.sum()
    empirical = np.vstack([c.targets[:, ref.dynamic_mask] for c in suite.cases])
    p = np.concatenate([np.full(len(c.targets), w / d)
                        for c, w, d in zip(suite.cases, weighted, ref.case_crps)])
    p /= p.sum()
    distance = abs(empirical[:, None] - empirical[None, :]).sum(axis=-1)
    half_pair = .5 * p @ distance @ p
    losses = []
    for case in suite.cases:
        d = abs(case.targets[:, None, ref.dynamic_mask] - empirical[None]).sum(axis=-1)
        losses.append((d @ p - half_pair).sum())
    assert weighted @ (1 - np.array(losses) / ref.case_crps) == pytest.approx(ref.certificate_gap)


def test_weight_raw_floor_mask_and_divergence(scored_suite):
    suite, ref = scored_suite
    forecasts = [c.targets[None].copy() for c in suite.cases]
    for f in forecasts:
        f[:, :, -1] = 1000.
    forecasts[0][:, :, :-1] += 10
    score = score_ensemble_trajectories(suite, forecasts, np.zeros((1, 5)), [1], ref)
    assert score["case_skills"][1:] == [1., 1., 1.]
    expected = 1. - 10 * 32 * 4 / ref.case_crps[0]
    assert score["skill_raw"] == pytest.approx((expected + 5.) / 6.)
    assert score["skill_display"] == -1.
    assert score["normalized_mse"] > 100.
    forecasts[1] = None
    score = score_ensemble_trajectories(suite, forecasts, np.zeros((1, 5)), [1], ref)
    assert score["divergent_probes"] == [1] and score["divergence_count"] == 1
    assert score["case_skills"][1] == -1.
    assert score["normalized_mse"] is None


def test_extreme_finite_spread_preserves_raw_skill_in_finite_json(scored_suite):
    import json
    from organon.score.ensemble import crps_skill, mean_skill
    from organon.score.aggregate import summarize

    # A legal broad Gaussian on a nearly constant target can exceed binary64
    # only after division by the empirical reference. Integer JSON remains finite.
    score = crps_skill(np.array([1e307, 1e307]), .001)
    assert isinstance(score, int) and score < -(10 ** 309)
    averaged = mean_skill([score, score], [.25, .75])
    summary = summarize({1: averaged, 2: 0.})
    assert "E+" in summary.format()
    assert json.loads(json.dumps(summary.as_dict(), allow_nan=False))["by_seed"]["1"] == averaged
    suite, ref = scored_suite
    ensemble = EnsemblePredictor.from_payload({"members": [
        {"predictor": best_constant_payload(suite), "spread": [1e308] * 5}]})
    result = evaluate_ensemble_predictor(ensemble, suite, ref)
    assert result["skill_display"] == -1 and result["skill_raw"] < -1e305
    json.dumps(result, allow_nan=False)


def test_v16_secondary_matches_unchanged_evaluator_and_failed_member(scored_suite):
    suite, ref = scored_suite
    payload = best_constant_payload(suite)
    ensemble = EnsemblePredictor.from_payload(payload)
    result = evaluate_ensemble_predictor(ensemble, suite, ref)
    legacy = evaluate_restricted_predictor(ensemble.members[0], suite)
    assert result["normalized_mse"] == pytest.approx(legacy["normalized_mse"])

    # A genuine finite, legal unstable state only diverges when actuator 1 is driven.
    unstable = {
        **payload, "coupling_matrix": [[-1e6]],
        "actuator_map": [[0.], [1.], [0.], [0.]],
    }
    ensemble = EnsemblePredictor.from_payload({"members": [
        {"predictor": payload}, {"predictor": unstable}]})
    result = evaluate_ensemble_predictor(ensemble, suite, ref)
    assert result["divergent_probes"] == [1, 3]
    assert result["case_skills"][1::2] == [-1., -1.]
    assert len(result["case_skills"]) == 4


def test_independent_seed_start_cannot_evade_certificate(scored_suite):
    from dataclasses import replace

    suite, ref = scored_suite
    # Change only the optimizer seed. This independent fit is not one of the
    # challengers used to select the denominator. The CDF bound still holds.
    competitor = fit_constant_ensemble_reference(replace(suite, seed=3103))
    forecast = [np.broadcast_to(competitor.means[:, None], (len(competitor.weights), *c.targets.shape))
                for c in suite.cases]
    skill = score_ensemble_trajectories(suite, forecast, competitor.spreads,
                                        competitor.weights, ref)["skill_raw"]
    assert skill <= ref.certificate_gap + 2e-14


def test_structure_member_weights_also_apply_to_count_matched_null():
    from organon.score import trusted_oracle_payload, zero_dynamical_payload
    from organon.score.structure import ensemble_structure_f1
    from organon.sim import SimulationUniverse

    universe = SimulationUniverse(1703)
    ensemble = {"members": [
        {"predictor": trusted_oracle_payload(universe), "weight": .25},
        {"predictor": zero_dynamical_payload(), "weight": .75},
    ]}
    score = ensemble_structure_f1(universe, ensemble)
    assert score["f1"] == {"visible": .25, "hidden": .25, "dead": .25}
    assert score["same_count_null"]["dead"] == .25 / 5
