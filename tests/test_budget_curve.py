from decimal import Decimal

import pytest

from organon.labos.credits import CreditMeter, CreditPrices
from organon.score.budget_curve import score_budget_curve


def test_exact_standing_curve_and_censored_tail():
    rows = [{"lab_credits_spent": "20", "skill_raw": .60},
            {"lab_credits_spent": "40", "skill_raw": .90},
            {"lab_credits_spent": "40", "skill_raw": .70}]
    completed = score_budget_curve(100, 60, rows, carry_final=True)
    assert completed["budget_averaged_skill"] == .54
    assert completed["credits_to_first_attainment"] == {"50_percent": "20", "90_percent": "40"}
    interrupted = score_budget_curve(100, 60, rows, carry_final=False)
    assert interrupted["budget_averaged_skill"] is None
    assert interrupted["observed_area_divided_by_offer"] == .26
    with pytest.raises(ValueError, match="settled lab spend"):
        score_budget_curve(100, 35, rows, carry_final=False)


def test_unsubmitted_curve_is_null_and_accepted_scores_are_floored():
    empty = score_budget_curve(100, 40, [], carry_final=True)
    assert empty["budget_averaged_skill"] == 0
    assert empty["no_submission"] and empty["first_submission"] is None
    row = {"lab_credits_spent": "20", "skill_raw": -4, "research_elapsed_seconds": 12}
    result = score_budget_curve(100, 40, [row], carry_final=True)
    assert result["budget_averaged_skill"] == -.80
    assert not result["no_submission"]
    assert result["first_submission"] == {"lab_credits_spent": "20", "research_elapsed_seconds": 12}


def test_uncapped_meter_keeps_finite_reservations_and_native_token_accounting():
    meter = CreditMeter(None, CreditPrices(token_per_1k=Decimal(1000)))
    estimate = meter.reserve(agent_id="director", amount=64_000)
    meter.settle_tokens(estimate, total_tokens=32_010, prompt_tokens=10, completion_tokens=32_000,
                        reasoning_tokens=31_200)
    snapshot = meter.snapshot()
    assert snapshot["starting_credits"] is snapshot["available"] is snapshot["remaining"] is None
    assert snapshot["spent"] == "32000"
    assert snapshot["token_usage"]["reported_reasoning_tokens"] == 31_200
    assert not meter.exhausted
