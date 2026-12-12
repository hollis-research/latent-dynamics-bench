"""Trusted scoring for the O-006d standing-submission curve."""

from decimal import Decimal
from math import isfinite


def score_budget_curve(offer, spent, submissions, *, carry_final, penalize_no_submission=False,
                       skill_field="skill_raw", pre_submission_rule="null"):
    """Integrate the exact submission step function, with no hidden-test feedback."""
    offer, spent = Decimal(offer), Decimal(spent)
    if not 0 <= spent <= offer or offer <= 0:
        raise ValueError("invalid lab offer or spend")
    if pre_submission_rule not in {"null", "min_zero_final"}:
        raise ValueError("unknown pre-submission rule")
    submissions = list(submissions)
    initial_skill = 0.0
    if pre_submission_rule == "min_zero_final":
        if submissions:
            final_grade = submissions[-1][skill_field]
            if not isfinite(final_grade):
                raise ValueError("final standing grade must be finite")
            initial_skill = min(0.0, max(-1.0, final_grade))
        elif penalize_no_submission and carry_final:
            initial_skill = -1.0
    left, skill = Decimal(0), initial_skill
    area = Decimal(0)
    milestones = {"50_percent": None, "90_percent": None}
    first = None
    for row in submissions:
        credit, grade = Decimal(row["lab_credits_spent"]), row[skill_field]
        if not left <= credit <= spent or not isfinite(grade):
            raise ValueError("submission grades must follow settled lab spend")
        area += (credit - left) * Decimal(str(skill))
        left, skill = credit, max(-1.0, grade)
        if first is None:
            first = {"lab_credits_spent": str(credit),
                     "research_elapsed_seconds": row.get("research_elapsed_seconds")}
        for label, target in (("50_percent", .50), ("90_percent", .90)):
            if milestones[label] is None and skill >= target:
                milestones[label] = str(credit)
    scored_to = offer if carry_final else spent
    area += (scored_to - left) * Decimal(str(skill))
    if first is None and penalize_no_submission and carry_final:
        area, skill = -offer, -1.0
    return {
        "budget_averaged_skill": float(area / offer) if scored_to == offer else None,
        "observed_area_divided_by_offer": float(area / offer),
        "scored_through_lab_credits": str(scored_to),
        "lab_offer": str(offer),
        "final_standing_skill": skill,
        "initial_standing_skill": initial_skill,
        "pre_submission_rule": pre_submission_rule,
        "curve_skill_floor": -1.0,
        "dynamics_free_null": 0.0,
        "no_submission": first is None,
        "first_submission": first,
        "credits_to_first_attainment": milestones,
    }
