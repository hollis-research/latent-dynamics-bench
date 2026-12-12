"""Tests for the frozen O-008b-D12 Lab-Equivalent Budget (LEB) module."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from organon.score.leb import (
    HEADROOM_MIN_WORLDS,
    HEADROOM_THRESHOLD,
    HEADROOM_TOTAL_WORLDS,
    POSITIVE_MULTIPLIERS,
    fit_reference_curve,
    interval_median,
    isotonic_nondecreasing,
    select_reference_lab,
    summarize_model_leb,
    world_leb,
)


class TestConstants:
    def test_frozen_constants(self) -> None:
        assert POSITIVE_MULTIPLIERS == (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
        assert HEADROOM_THRESHOLD == 0.95
        assert HEADROOM_MIN_WORLDS == 5
        assert HEADROOM_TOTAL_WORLDS == 7


class TestIsotonicNondecreasing:
    def test_already_monotone_unchanged(self) -> None:
        vals = [0.1, 0.25, 0.25, 0.6, 0.95]
        assert isotonic_nondecreasing(vals) == pytest.approx(vals)

    def test_empty_input(self) -> None:
        assert isotonic_nondecreasing([]) == []
        assert isotonic_nondecreasing([], weights=[]) == []

    def test_single_value(self) -> None:
        assert isotonic_nondecreasing([0.42]) == pytest.approx([0.42])

    def test_strictly_decreasing_pools_to_global_mean(self) -> None:
        vals = [0.9, 0.7, 0.5, 0.3]
        assert isotonic_nondecreasing(vals) == pytest.approx([0.6, 0.6, 0.6, 0.6])

    def test_adjacent_and_cascading_merges(self) -> None:
        vals = [0.2, 0.6, 0.4, 0.5, 0.8, 0.92, 0.88]
        fitted = isotonic_nondecreasing(vals)
        assert fitted == pytest.approx([0.2, 0.5, 0.5, 0.5, 0.8, 0.9, 0.9])
        assert all(a <= b for a, b in zip(fitted, fitted[1:], strict=False))
        assert sum(fitted) == pytest.approx(sum(vals))

    def test_weighted_pava_and_kkt_optimality(self) -> None:
        vals = [0.6, 0.3, 0.9, 0.8, 0.7]
        weights = [10.0, 5.0, 2.0, 3.0, 5.0]
        fitted = isotonic_nondecreasing(vals, weights=weights)
        # First block: (10*0.6 + 5*0.3)/15 = 0.5
        # Second block: (2*0.9 + 3*0.8 + 5*0.7)/10 = 0.77
        assert fitted == pytest.approx([0.5, 0.5, 0.77, 0.77, 0.77])
        # Weighted sum conservation and KKT optimality on cumulative weighted residuals
        weighted_residuals = [w * (y - f) for w, y, f in zip(weights, vals, fitted, strict=True)]
        assert sum(weighted_residuals) == pytest.approx(0.0)
        running = 0.0
        for idx, res in enumerate(weighted_residuals):
            running += res
            assert running >= -1e-12
            if idx + 1 < len(fitted) and fitted[idx] < fitted[idx + 1]:
                assert running == pytest.approx(0.0)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="weights length"):
            isotonic_nondecreasing([0.1, 0.2], weights=[1.0])
        with pytest.raises(ValueError, match="strictly positive"):
            isotonic_nondecreasing([0.1, 0.2], weights=[1.0, 0.0])
        with pytest.raises(ValueError, match="finite"):
            isotonic_nondecreasing([0.1, float("nan")])
        with pytest.raises(ValueError, match="finite"):
            isotonic_nondecreasing([0.1, True])  # type: ignore[list-item]


class TestSelectReferenceLab:
    def test_five_of_seven_strictly_above_95_selects_adaptive(self) -> None:
        means = [0.9501, 0.96, 0.97, 0.98, 0.99, 0.95, 0.80]
        res = select_reference_lab(means)
        assert res["selected_reference"] == "adaptive"
        assert res["passes_headroom"] is True
        assert res["passing_worlds"] == 5
        assert res["total_worlds"] == 7
        assert res["required_worlds"] == 5
        assert res["threshold"] == 0.95
        assert res["adaptive_8x_means"] == pytest.approx(means)

    def test_exact_095_does_not_pass_strict_inequality(self) -> None:
        # Four strictly above 0.95 and one exact 0.95 => fails headroom -> best_plan
        means = [0.95, 0.96, 0.97, 0.98, 0.99, 0.90, 0.85]
        res = select_reference_lab(means)
        assert res["selected_reference"] == "best_plan"
        assert res["passes_headroom"] is False
        assert res["passing_worlds"] == 4

    def test_wrong_world_count_raises(self) -> None:
        with pytest.raises(ValueError, match="expected 7 public worlds"):
            select_reference_lab([0.99] * 6)


class TestFitReferenceCurve:
    def test_sorts_ascending_and_smooths_with_pava(self) -> None:
        mults = [8.0, 0.125, 4.0, 1.0, 0.25, 2.0, 0.5]
        means = [0.88, 0.20, 0.92, 0.70, 0.40, 0.85, 0.55]
        curve = fit_reference_curve(mults, means)
        assert curve["multipliers"] == list(POSITIVE_MULTIPLIERS)
        assert curve["raw_means"] == pytest.approx([0.20, 0.40, 0.55, 0.70, 0.85, 0.92, 0.88])
        assert curve["fitted_skills"] == pytest.approx([0.20, 0.40, 0.55, 0.70, 0.85, 0.90, 0.90])
        assert curve["zero_skill"] == 0.0
        assert curve["max_multiplier"] == 8.0
        assert curve["fitted_endpoint"] == pytest.approx(0.90)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="strictly positive"):
            fit_reference_curve([0.0, 1.0], [0.0, 0.5])
        with pytest.raises(ValueError, match="strictly distinct"):
            fit_reference_curve([1.0, 1.0], [0.4, 0.6])
        with pytest.raises(ValueError, match="non-empty"):
            fit_reference_curve([], [])
        with pytest.raises(ValueError, match="same length"):
            fit_reference_curve([0.5, 1.0], [0.2])


class TestWorldLebD12:
    @pytest.fixture
    def standard_curve(self) -> dict:
        # PAVA pools (4x=0.92, 8x=0.88) -> 0.90 and (0.25x=0.50, 0.5x=0.40) -> 0.45.
        raw_means = [0.20, 0.50, 0.40, 0.70, 0.85, 0.92, 0.88]
        return fit_reference_curve(POSITIVE_MULTIPLIERS, raw_means, zero_skill=0.0)

    def test_below_no_data_left_censored(self, standard_curve: dict) -> None:
        res = world_leb(-0.15, standard_curve)
        assert res["status"] == "below_no_data"
        assert res["label"] == "below no data"
        assert res["lower"] == 0.0
        assert res["upper"] == 0.0
        assert res["point"] == 0.0
        assert res["censored"] is True
        assert res["final_skill"] == -0.15

    def test_at_no_data_exact_and_within_tol(self, standard_curve: dict) -> None:
        for val in (0.0, -5e-13, 5e-13):
            res = world_leb(val, standard_curve)
            assert res["status"] == "at_no_data"
            assert res["label"] == "0x (at the no-data level)"
            assert res["lower"] == 0.0
            assert res["upper"] == 0.0
            assert res["point"] == 0.0
            assert res["censored"] is False

    def test_linear_in_budget_between_zero_and_first_positive_grid(
        self, standard_curve: dict
    ) -> None:
        # Between (0.0, 0.0) and (0.125, 0.20), linear in budget:
        # skill=0.10 => 0.0625x; skill=0.05 => 0.03125x
        mid = world_leb(0.10, standard_curve)
        assert mid["status"] == "interior"
        assert mid["censored"] is False
        assert mid["lower"] == pytest.approx(0.0625)
        assert mid["upper"] == pytest.approx(0.0625)
        assert mid["point"] == pytest.approx(0.0625)
        assert mid["is_interval"] is False

        quarter = world_leb(0.05, standard_curve)
        assert quarter["point"] == pytest.approx(0.03125)

    def test_log_budget_interpolation_above_first_grid_point(
        self, standard_curve: dict
    ) -> None:
        # fitted = [0.20, 0.45, 0.45, 0.70, 0.85, 0.90, 0.90]
        # Halfway between 1x (0.70) and 2x (0.85) is 0.775 => sqrt(1 * 2) = sqrt(2)
        res = world_leb(0.775, standard_curve)
        expected = math.sqrt(2.0)
        assert res["status"] == "interior"
        assert res["censored"] is False
        assert res["lower"] == pytest.approx(expected)
        assert res["upper"] == pytest.approx(expected)
        assert res["point"] == pytest.approx(expected)
        assert res["is_interval"] is False

        # One-third of the way from 0.125x (0.20) to 0.25x (0.45) => 0.125 * 2^(1/3)
        res2 = world_leb(0.20 + 0.25 / 3.0, standard_curve)
        assert res2["point"] == pytest.approx(0.125 * (2.0 ** (1.0 / 3.0)))

    def test_exact_plateau_returns_interval_and_geometric_midpoint(
        self, standard_curve: dict
    ) -> None:
        # Plateau at 0.45 spans [0.25, 0.5]
        res = world_leb(0.45, standard_curve)
        assert res["status"] == "interior"
        assert res["censored"] is False
        assert res["lower"] == pytest.approx(0.25)
        assert res["upper"] == pytest.approx(0.5)
        assert res["point"] == pytest.approx(math.sqrt(0.25 * 0.5))
        assert res["is_interval"] is True
        assert res["label"] == "[0.25x, 0.5x]"

    def test_right_censoring_uses_fitted_endpoint_not_raw_8x(
        self, standard_curve: dict
    ) -> None:
        # Raw 4x=0.92, raw 8x=0.88, fitted isotonic endpoint = 0.90.
        # 0.89 is ABOVE raw 8x (0.88) but BELOW fitted endpoint (0.90) => interior!
        below_fitted = world_leb(0.89, standard_curve)
        assert below_fitted["status"] == "interior"
        assert below_fitted["censored"] is False
        # Between 2x (0.85) and 4x (0.90): frac = 0.04/0.05 = 0.8 => 2 * 2^0.8
        assert below_fitted["point"] == pytest.approx(2.0 * (2.0**0.8))

        # 0.90 hits the top plateau [4x, 8x] => interior interval, not right-censored.
        at_fitted = world_leb(0.90, standard_curve)
        assert at_fitted["status"] == "interior"
        assert at_fitted["censored"] is False
        assert at_fitted["lower"] == pytest.approx(4.0)
        assert at_fitted["upper"] == pytest.approx(8.0)
        assert at_fitted["point"] == pytest.approx(math.sqrt(32.0))

        # 0.91 is BELOW raw 4x (0.92) but STRICTLY ABOVE fitted endpoint (0.90) => >=8x!
        above_fitted = world_leb(0.91, standard_curve)
        assert above_fitted["status"] == "right_censored"
        assert above_fitted["label"] == ">=8x"
        assert above_fitted["lower"] == 8.0
        assert math.isinf(above_fitted["upper"])
        assert above_fitted["point"] is None
        assert above_fitted["censored"] is True

    def test_exact_single_grid_point_match(self, standard_curve: dict) -> None:
        res = world_leb(0.70, standard_curve)
        assert res["status"] == "interior"
        assert res["lower"] == 1.0
        assert res["upper"] == 1.0
        assert res["point"] == 1.0
        assert res["is_interval"] is False
        assert res["label"] == "1x"

    def test_negative_low_budget_reference_points(self) -> None:
        # Reference lab performs below 0x at 0.125x and 0.25x, recovers at 0.5x and 1x.
        curve = fit_reference_curve([0.125, 0.25, 0.5, 1.0], [-0.2, -0.05, 0.3, 0.8])
        assert world_leb(-0.1, curve)["status"] == "below_no_data"
        assert world_leb(0.0, curve)["status"] == "at_no_data"
        # Skill 0.125 is halfway between -0.05 (0.25x) and 0.30 (0.5x)
        res = world_leb(0.125, curve)
        assert res["status"] == "interior"
        assert res["point"] == pytest.approx(math.sqrt(0.25 * 0.5))
        assert world_leb(0.85, curve)["label"] == ">=1x"

    def test_monotonicity_across_dense_grid(self, standard_curve: dict) -> None:
        skills = np.linspace(-0.5, 1.2, 200)
        lowers = [world_leb(float(s), standard_curve)["lower"] for s in skills]
        uppers = [world_leb(float(s), standard_curve)["upper"] for s in skills]
        assert all(a <= b + 1e-12 for a, b in zip(lowers, lowers[1:], strict=False))
        assert all(a <= b + 1e-12 for a, b in zip(uppers, uppers[1:], strict=False))


class TestIntervalMedian:
    def test_exact_point_intervals(self) -> None:
        res = interval_median([(0.5, 0.5), (2.0, 2.0), (1.0, 1.0)])
        assert res["lower"] == 1.0
        assert res["upper"] == 1.0
        assert res["point"] == 1.0
        assert res["censored"] is False
        assert res["is_interval"] is False
        assert res["label"] == "1x"

    def test_finite_interval_median(self) -> None:
        # Odd count with overlapping plateau intervals
        res = interval_median([(0.25, 0.5), (0.5, 2.0), (4.0, 4.0)])
        assert res["lower"] == pytest.approx(0.5)
        assert res["upper"] == pytest.approx(2.0)
        assert res["point"] == pytest.approx(1.0)
        assert res["censored"] is False
        assert res["is_interval"] is True
        assert res["label"] == "[0.5x, 2x]"

    def test_right_censored_minority_stays_finite(self) -> None:
        # 1 of 3 right-censored => median upper is still finite
        res = interval_median([(0.5, 0.5), (2.0, 2.0), (8.0, float("inf"))])
        assert res["lower"] == 2.0
        assert res["upper"] == 2.0
        assert res["point"] == 2.0
        assert res["right_censored"] is False

    def test_right_censored_majority_and_even_half(self) -> None:
        # 2 of 3 right-censored => >=8x
        res_odd = interval_median([(0.5, 0.5), (8.0, float("inf")), (8.0, float("inf"))])
        assert res_odd["lower"] == 8.0
        assert math.isinf(res_odd["upper"])
        assert res_odd["point"] is None
        assert res_odd["right_censored"] is True
        assert res_odd["censored"] is True
        assert res_odd["label"] == ">=8x"

        # 2 of 4 right-censored => lower=(1.0+8.0)/2=4.5, upper=inf => >=4.5x
        res_even = interval_median(
            [(0.5, 0.5), (1.0, 1.0), (8.0, float("inf")), (8.0, float("inf"))]
        )
        assert res_even["lower"] == pytest.approx(4.5)
        assert math.isinf(res_even["upper"])
        assert res_even["point"] is None
        assert res_even["right_censored"] is True
        assert res_even["label"] == ">=4.5x"

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            interval_median([])
        with pytest.raises(ValueError, match="exceeds upper"):
            interval_median([(2.0, 1.0)])
        with pytest.raises(ValueError, match="non-negative"):
            interval_median([(-0.1, 1.0)])


class TestSummarizeModelLeb:
    def _make_world(
        self, lower: float, upper: float, status: str
    ) -> dict[str, object]:
        return {"lower": lower, "upper": upper, "status": status}

    def test_twelve_world_suite_summary_and_status_counts(self) -> None:
        curve = fit_reference_curve(
            POSITIVE_MULTIPLIERS, [0.20, 0.40, 0.55, 0.70, 0.85, 0.90, 0.90]
        )
        by_gym = {
            "mechanics": [
                world_leb(-0.10, curve),  # below_no_data
                world_leb(0.00, curve),   # at_no_data
                world_leb(0.70, curve),   # 1x interior
            ],
            "thermal": [
                world_leb(0.40, curve),   # 0.25x interior
                world_leb(0.70, curve),   # 1x interior
                world_leb(0.85, curve),   # 2x interior
            ],
            "kinetics": [
                world_leb(0.70, curve),   # 1x interior
                world_leb(0.90, curve),   # [4x, 8x] plateau interior
                world_leb(0.95, curve),   # >=8x right_censored
            ],
            "gene_regulation": [
                world_leb(0.55, curve),   # 0.5x interior
                world_leb(0.85, curve),   # 2x interior
                world_leb(0.99, curve),   # >=8x right_censored
            ],
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            summary = summarize_model_leb(by_gym, resamples=4_000, seed=1703)
        assert not caught

        assert summary["world_count"] == 12
        assert summary["gym_count"] == 4
        assert summary["status_counts"] == {
            "below_no_data": 1,
            "at_no_data": 1,
            "interior": 8,
            "right_censored": 2,
        }
        # Per-gym medians
        assert summary["per_gym"]["mechanics"]["median"]["point"] == 0.0
        assert summary["per_gym"]["thermal"]["median"]["point"] == pytest.approx(1.0)
        assert summary["per_gym"]["kinetics"]["median"]["lower"] == pytest.approx(4.0)
        assert summary["per_gym"]["kinetics"]["median"]["upper"] == pytest.approx(8.0)
        assert summary["per_gym"]["gene_regulation"]["median"]["point"] == pytest.approx(2.0)

        # Overall 12-world sorted lowers:
        # [0, 0, 0.25, 0.5, 1, 1, 1, 2, 2, 4, 8, 8] => med = (1 + 1)/2 = 1.0
        # Overall 12-world sorted uppers:
        # [0, 0, 0.25, 0.5, 1, 1, 1, 2, 2, 8, inf, inf] => med = (1 + 1)/2 = 1.0
        assert summary["overall_median"]["lower"] == pytest.approx(1.0)
        assert summary["overall_median"]["upper"] == pytest.approx(1.0)
        assert summary["overall_median"]["right_censored"] is False

        ci = summary["bootstrap_ci"]
        assert ci["level"] == 0.95
        assert ci["strata"] == "gym"
        assert ci["unit"] == "world"
        assert ci["resamples"] == 4_000
        assert ci["seed"] == 1703
        assert 0.0 <= ci["lower"] <= summary["overall_median"]["lower"]
        assert summary["overall_median"]["upper"] <= ci["upper"]

    def test_gym_stratification_prevents_unstratified_censoring_bleed(self) -> None:
        # 1 gym completely right-censored (3 worlds), 3 gyms all 1x (9 worlds).
        # Under gym-stratified resampling, EVERY resample has exactly 3 censored
        # worlds and 9 worlds at 1x, so every resampled median is strictly 1.0.
        by_gym = {
            "g1": [self._make_world(8.0, float("inf"), "right_censored")] * 3,
            "g2": [self._make_world(1.0, 1.0, "interior")] * 3,
            "g3": [self._make_world(1.0, 1.0, "interior")] * 3,
            "g4": [self._make_world(1.0, 1.0, "interior")] * 3,
        }
        summary = summarize_model_leb(by_gym, resamples=2_000, seed=1703)
        assert summary["overall_median"]["lower"] == 1.0
        assert summary["overall_median"]["upper"] == 1.0
        assert summary["bootstrap_ci"]["lower"] == 1.0
        assert summary["bootstrap_ci"]["upper"] == 1.0
        assert summary["bootstrap_ci"]["right_censored"] is False

    def test_right_censored_bootstrap_ci_without_warnings_or_nan(self) -> None:
        # 2 gyms all right-censored (6 worlds), 2 gyms at 2x (6 worlds).
        # Every stratified resample has 6 right-censored worlds => med_upper=inf,
        # med_lower=(2+8)/2=5.0.
        by_gym = {
            "g1": [self._make_world(8.0, float("inf"), "right_censored")] * 3,
            "g2": [self._make_world(8.0, float("inf"), "right_censored")] * 3,
            "g3": [self._make_world(2.0, 2.0, "interior")] * 3,
            "g4": [self._make_world(2.0, 2.0, "interior")] * 3,
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            summary = summarize_model_leb(by_gym, resamples=2_000, seed=1703)
        assert not caught
        assert summary["overall_median"]["lower"] == pytest.approx(5.0)
        assert math.isinf(summary["overall_median"]["upper"])
        assert summary["overall_median"]["label"] == ">=5x"
        assert summary["bootstrap_ci"]["lower"] == pytest.approx(5.0)
        assert math.isinf(summary["bootstrap_ci"]["upper"])
        assert summary["bootstrap_ci"]["right_censored"] is True
        assert summary["bootstrap_ci"]["label"] == ">=5x"

    def test_deterministic_and_invariant_to_gym_dict_order(self) -> None:
        g_a = [
            self._make_world(0.25, 0.5, "interior"),
            self._make_world(1.0, 1.0, "interior"),
            self._make_world(8.0, float("inf"), "right_censored"),
        ]
        g_b = [
            self._make_world(0.0, 0.0, "below_no_data"),
            self._make_world(2.0, 4.0, "interior"),
            self._make_world(8.0, float("inf"), "right_censored"),
        ]
        s1 = summarize_model_leb({"alpha": g_a, "beta": g_b}, resamples=2_000, seed=1703)
        s2 = summarize_model_leb({"beta": g_b, "alpha": g_a}, resamples=2_000, seed=1703)
        assert s1 == s2

    def test_validation_errors(self) -> None:
        valid = {"g1": [self._make_world(1.0, 1.0, "interior")]}
        with pytest.raises(ValueError, match="non-empty"):
            summarize_model_leb({})
        with pytest.raises(ValueError, match="at least one"):
            summarize_model_leb({"g1": []})
        with pytest.raises(ValueError, match="invalid LEB status"):
            summarize_model_leb({"g1": [self._make_world(1.0, 1.0, "unknown")]})
        with pytest.raises(ValueError, match="positive integer"):
            summarize_model_leb(valid, resamples=0)
