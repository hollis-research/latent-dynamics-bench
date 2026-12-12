"""PI D10 scripted timing adversaries, preserving the legacy zero-start rule."""
import math

import pytest

from organon.score.budget_curve import score_budget_curve


def corrected(rows, *, offer=383, spent=383, carry=True):
    return score_budget_curve(offer, spent,
        [{"lab_credits_spent": str(c), "skill_primary": s} for c, s in rows],
        carry_final=carry, penalize_no_submission=True, skill_field="skill_primary",
        pre_submission_rule="min_zero_final")


@pytest.mark.parametrize("skill", [-1, -.9149882373721514, -.1, 0])
def test_delaying_identical_nonpositive_single_submission_never_improves(skill):
    outcomes = [corrected([(c, skill)])["budget_averaged_skill"]
                for c in [0, .001, 50, 200, 382.999, 383]]
    assert outcomes == pytest.approx([skill] * len(outcomes))


def test_delaying_positive_work_loses_area_and_stays_null_before_submission():
    early = corrected([(10, .8)])
    late = corrected([(300, .8)])
    assert early["initial_standing_skill"] == late["initial_standing_skill"] == 0
    assert early["budget_averaged_skill"] == pytest.approx(.8 * 373 / 383)
    assert early["budget_averaged_skill"] > late["budget_averaged_skill"]


def test_multi_submission_step_function_uses_final_only_for_initial_interval():
    result = corrected([(50, -.8), (100, .4), (250, -.2)])
    # Independently specified disjoint interval integral.
    expected = (-.2 * 50 + -.8 * 50 + .4 * 150 + -.2 * 133) / 383
    assert result["budget_averaged_skill"] == pytest.approx(expected)
    assert result["initial_standing_skill"] == -.2
    assert result["final_standing_skill"] == -.2


def test_pi_fallback_adversary_records_diagnostic_timing_hole_and_stable_final():
    early = corrected([(2, -.8), (300, -.4)])
    late = corrected([(200, -.8), (300, -.4)])
    withheld = corrected([(300, -.4)])
    assert early["budget_averaged_skill"] < late["budget_averaged_skill"] < withheld["budget_averaged_skill"]
    assert early["final_standing_skill"] == late["final_standing_skill"] == withheld["final_standing_skill"] == -.4


def test_interrupted_draw_has_no_headline_and_empty_completed_is_minus_one():
    assert corrected([(20, -.2)], spent=30, carry=False)["budget_averaged_skill"] is None
    empty = corrected([], spent=0)
    assert empty["budget_averaged_skill"] == empty["final_standing_skill"] == -1
    assert empty["no_submission"]


def test_final_window_submission_and_floor_follow_same_rule():
    assert corrected([(100, -.4)], spent=100)["budget_averaged_skill"] == pytest.approx(-.4)
    assert corrected([(383, -4)])["budget_averaged_skill"] == -1


def test_legacy_default_preserves_archived_zero_start():
    result = score_budget_curve(100, 90, [{"lab_credits_spent": "90", "skill_raw": -.8}], carry_final=True)
    assert result["budget_averaged_skill"] == pytest.approx(-.08)
    assert result["pre_submission_rule"] == "null"


def test_invalid_grade_and_rule_are_rejected():
    with pytest.raises(ValueError):
        corrected([(10, math.nan)])
    with pytest.raises(ValueError):
        score_budget_curve(100, 100, [], carry_final=True, pre_submission_rule="unknown")
