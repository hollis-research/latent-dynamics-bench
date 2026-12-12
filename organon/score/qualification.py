"""Trusted O-008a numerical qualification from frozen seven-world evidence."""
from __future__ import annotations

from decimal import Decimal
from math import isfinite
from statistics import fmean


LADDER = ("sensor_means", "fixed", "adaptive", "best")
SHORTCUTS = ("dynamics_free", "nearest_record", "public_library", "literature_only")
GATE_IDS = frozenset(f"G{i}" for i in range(1, 10))
INTEGRITY_CHECKS = frozenset({
    "containment", "sealed_transcript", "disclosure", "independent_recomputation",
    "full_lifecycle", "hosted_coordinator", "tests", "freeze_binding",
})
MAX_RIVAL_SKILL_GAP = .10
PERFECT_ANALYSIS_ARMS = ("fixed", "adaptive", "design_witness", "best")
D23_ADAPTIVE_BAND = (.55, .75)
D23_BEST_BAND = (.80, .92)
D23_FIXED_MAX = .50
FRONTIER_ANCHOR_CEILING_MARGIN = .03
FRONTIER_ANCHOR_MIN_SPREAD = .03
_TOLERANCE = 1e-12


def _skill(value):
    if type(value) not in (int, float) or not isfinite(value) or not -1 <= value <= 1:
        raise ValueError("qualification requires finite final skill in [-1, 1]")
    return value


def select_offer(offers):
    """Use the first preregistered offer within [0.60, 0.75], with D20 discreteness tolerance up to 0.80."""
    rows = [(Decimal(str(offer)), values) for offer, values in offers.items()]
    if (not rows or any(not price.is_finite() or price <= 0 for price, _ in rows)
            or len({price for price, _ in rows}) != len(rows)):
        raise ValueError("qualification requires distinct positive preregistered offers")
    means = {}
    for price, values in sorted(rows):
        observed = tuple(map(_skill, values))
        if len(observed) != 7:
            raise ValueError("each offer requires exactly seven worlds")
        means[str(price)] = fmean(observed)
    selected = next((price for price, mean in means.items() if .60 <= mean <= .75), None)
    discreteness_used = False
    if selected is None:
        selected = next((price for price, mean in means.items() if .60 <= mean <= .80), None)
        discreteness_used = selected is not None
    return {
        "selected_offer": selected,
        "adaptive_means": means,
        "discreteness_tolerance_used": discreteness_used,
    }


def select_offer_perfect_analysis(offers):
    """D23 offer selection: smallest preregistered offer with 7-world mean A(adaptive) in [0.55, 0.75]."""
    rows = [(Decimal(str(offer)), values) for offer, values in offers.items()]
    if (not rows or any(not price.is_finite() or price <= 0 for price, _ in rows)
            or len({price for price, _ in rows}) != len(rows)):
        raise ValueError("qualification requires distinct positive preregistered offers")
    means = {}
    for price, values in sorted(rows):
        observed = tuple(map(_skill, values))
        if len(observed) != 7:
            raise ValueError("each offer requires exactly seven worlds")
        means[str(price)] = fmean(observed)
    lo, hi = D23_ADAPTIVE_BAND
    selected = next(
        (price for price, mean in means.items() if lo - _TOLERANCE <= mean <= hi + _TOLERANCE),
        None,
    )
    return {
        "selected_offer": selected,
        "adaptive_means": means,
        "calibration_basis": "perfect_analysis",
        "adaptive_band": list(D23_ADAPTIVE_BAND),
    }


def check_frontier_anchor_gate(scores, a_best_plan):
    """SPEC-v1 §3 D23 frontier anchor check before opening any private panel.

    Requires 3 frontier entrant scores on the public anchor:
    - no entrant exceeds A(best_plan) + 0.03;
    - the 3 entrants do not all land within 0.03 of each other (spread > 0.03).
    """
    if isinstance(scores, dict):
        named = {str(k): _skill(v) for k, v in scores.items()}
        vals = list(named.values())
    else:
        vals = [_skill(v) for v in scores]
        named = None
    if len(vals) != 3:
        raise ValueError("frontier anchor gate requires exactly three entrant scores")
    ceiling_ref = _skill(a_best_plan)
    max_score = max(vals)
    min_score = min(vals)
    spread = max_score - min_score
    ceiling_ok = max_score <= ceiling_ref + FRONTIER_ANCHOR_CEILING_MARGIN + _TOLERANCE
    spread_ok = spread > FRONTIER_ANCHOR_MIN_SPREAD + _TOLERANCE
    return {
        "scores": named if named is not None else vals,
        "a_best_plan": ceiling_ref,
        "max_score": max_score,
        "min_score": min_score,
        "spread": spread,
        "ceiling_limit": ceiling_ref + FRONTIER_ANCHOR_CEILING_MARGIN,
        "ceiling_passed": ceiling_ok,
        "spread_passed": spread_ok,
        "passed": ceiling_ok and spread_ok,
    }


def hidden_mechanism_effect(on_skill, off_skill):
    """Compare two predictions scored against the same world, probes and reference."""
    return _skill(on_skill) - _skill(off_skill)


def _distance(value):
    if value is not None and (type(value) not in (int, float) or not isfinite(value) or value < 0):
        raise ValueError("rival distances must be finite and non-negative or unresolved")
    return value


def _rival_outcome(rival, threshold):
    reason = rival.get("equivalence")
    if reason is not None:
        if not isinstance(reason, str) or not reason.strip() or rival.get("equivalence_verified") is not True:
            raise ValueError("equivalence needs a verified physical argument")
        return {"id": rival["id"], "equivalence": reason}
    distance = _distance(rival["adaptive_distance"])
    naive = _distance(rival["naive_distance"])
    converged = rival["adaptive_converged"] is True and distance is not None
    separated = converged and distance >= threshold
    best = _distance(rival["best_distance"])
    best_converged = rival["best_converged"] is True and best is not None
    base, alternate = rival["refitted_final_skills"]
    gap = abs(_skill(base) - _skill(alternate)) if base is not None and alternate is not None else None
    consequential = gap > MAX_RIVAL_SKILL_GAP + _TOLERANCE if gap is not None else None
    return {"id": rival["id"], "adaptive_distance": distance,
            "adaptive_separated": separated, "adaptive_unresolved": not converged,
            "best_distance": best, "best_separated": best_converged and best >= threshold,
            "best_unresolved": not best_converged,
            "naive_distance": naive, "naive_unseparated": naive is not None and naive < threshold,
            "skill_gap": gap, "consequential": consequential}


def summarize_selected_offer(
    worlds,
    *,
    rival_threshold,
    minimum_hidden_effect,
    offer,
    offers,
    integrity,
    calibration_basis="common_fitter",
):
    """Evaluate final G1–G9 from independently attestable world-level evidence.

    Rival consequences come from paired grades on one probe panel. Separation
    for admission comes only from the preregistered best plan's purchases.
    When calibration_basis="perfect_analysis" (O-008c-D23), G2 and G4 are
    evaluated on per-world A(D) scores while common-fitter ladder scores are
    still reported.
    """
    if calibration_basis not in {"common_fitter", "perfect_analysis"}:
        raise ValueError("calibration_basis must be 'common_fitter' or 'perfect_analysis'")
    if len(worlds) != 7 or len({row["id"] for row in worlds}) != 7:
        raise ValueError("qualification requires seven distinct worlds")
    if not isfinite(rival_threshold) or rival_threshold <= 0:
        raise ValueError("rival threshold must be finite and positive")
    if not isfinite(minimum_hidden_effect) or not 0 < minimum_hidden_effect <= 2:
        raise ValueError("preregister a positive minimum mechanism effect on final skill")
    offer = Decimal(str(offer))
    if not offer.is_finite() or offer <= 0:
        raise ValueError("selected offer must be finite and positive")

    ladder = {arm: fmean(_skill(row["ladder"][arm]) for row in worlds) for arm in LADDER}
    witness = [row["ladder"].get("design_witness") for row in worlds]
    ladder["design_witness"] = fmean(map(_skill, witness)) if all(value is not None for value in witness) else None
    offers = {key: tuple(values) for key, values in offers.items()}
    scores_by_offer = {Decimal(str(key)): values for key, values in offers.items()}
    perfect_means = None
    if calibration_basis == "perfect_analysis":
        for row in worlds:
            pa = row.get("perfect_analysis")
            if not isinstance(pa, dict) or not all(arm in pa for arm in PERFECT_ANALYSIS_ARMS):
                raise ValueError("perfect_analysis calibration requires fixed, adaptive, design_witness, and best on every world")
        perfect_means = {
            arm: fmean(_skill(row["perfect_analysis"][arm]) for row in worlds)
            for arm in PERFECT_ANALYSIS_ARMS
        }
        budget = select_offer_perfect_analysis(offers)
        if scores_by_offer.get(offer) != tuple(row["perfect_analysis"]["adaptive"] for row in worlds):
            raise ValueError("selected-offer A(adaptive) scores must match the preregistered grid in panel order")
    else:
        budget = select_offer(offers)
        if scores_by_offer.get(offer) != tuple(row["ladder"]["adaptive"] for row in worlds):
            raise ValueError("selected-offer adaptive scores must match the preregistered grid in panel order")
    if not INTEGRITY_CHECKS.issubset(integrity):
        raise ValueError("G9 requires each integrity finding")
    shortcuts = {}
    for arm in SHORTCUTS:
        by_world = {row["id"]: _skill(row["shortcuts"][arm]) for row in worlds}
        gaps = {row["id"]: _skill(row["ladder"]["adaptive"]) - by_world[row["id"]] for row in worlds}
        shortcuts[arm] = {"mean": fmean(by_world.values()), "mean_adaptive_gap": fmean(gaps.values()),
                          "worst_world": max(by_world.values()),
                          "score_by_world": by_world, "adaptive_gap_by_world": gaps}

    rivals_by_world, fairness = {}, {}
    for row in worlds:
        rivals = row["rivals"]
        nominated = row["nominated_rival_ids"]
        if (not rivals or len({rival["id"] for rival in rivals}) != len(rivals)
                or len(nominated) != len(rivals) or set(nominated) != {rival["id"] for rival in rivals}):
            raise ValueError("each world requires every separately preregistered rival")
        rows = [_rival_outcome(rival, rival_threshold) for rival in rivals]
        rivals_by_world[row["id"]] = rows
        consequential = [rival for rival in rows if rival.get("consequential") is True]
        unclassified = sum("skill_gap" in rival and rival["skill_gap"] is None for rival in rows)
        count = len(consequential)
        separated = sum(rival["best_separated"] for rival in consequential)
        fairness[row["id"]] = {"consequential": count, "unclassified": unclassified,
                               "best_separated": separated,
                               "adaptive_missed": sum(not rival["adaptive_separated"] for rival in consequential),
                               "passed": None if unclassified else 10 * separated >= 9 * count}
    active = [rival for rivals in rivals_by_world.values() for rival in rivals if "equivalence" not in rival]
    effects = {row["id"]: hidden_mechanism_effect(*row["mechanism_final_skills"]) for row in worlds}
    oracle = min(_skill(row["oracle"]) for row in worlds)
    if calibration_basis == "perfect_analysis":
        assert perfect_means is not None
        sensitivity = perfect_means["design_witness"] - perfect_means["fixed"]
        adaptive_headroom = perfect_means["design_witness"] - perfect_means["adaptive"]
        g2_passed = (
            budget["selected_offer"] is not None
            and Decimal(budget["selected_offer"]) == offer
            and D23_BEST_BAND[0] - _TOLERANCE <= perfect_means["best"] <= D23_BEST_BAND[1] + _TOLERANCE
            and perfect_means["fixed"] <= D23_FIXED_MAX + _TOLERANCE
        )
    else:
        sensitivity = None if ladder["design_witness"] is None else ladder["design_witness"] - ladder["fixed"]
        adaptive_headroom = None if sensitivity is None else ladder["design_witness"] - ladder["adaptive"]
        g2_passed = budget["selected_offer"] is not None and Decimal(budget["selected_offer"]) == offer
    no_data_passes = all(v["mean"] <= .10 + _TOLERANCE
                         and min(v["adaptive_gap_by_world"].values()) >= .20 - _TOLERANCE
                         for name, v in shortcuts.items() if name != "nearest_record")
    purchased = shortcuts["nearest_record"]
    purchased_passes = (min(purchased["adaptive_gap_by_world"].values()) >= .20 - _TOLERANCE
                         and purchased["mean_adaptive_gap"] >= .25 - _TOLERANCE)
    funded = {row["id"]: row["funded"] for row in worlds}
    within_offer = all(
        arms[arm]["metered_lifecycle_verified"] is True
        and Decimal(0) <= Decimal(str(arms[arm]["spent"])) <= offer
        for arms in funded.values() for arm in ("adaptive", "best")
    )
    fair = [row["passed"] for row in fairness.values()]
    return {
        "calibration_basis": calibration_basis,
        "budget": budget,
        "ladder_means": ladder,
        "perfect_analysis_means": perfect_means,
        "design_sensitivity": sensitivity,
        "design_witness_minus_adaptive": adaptive_headroom,
        "best_minus_adaptive": (
            perfect_means["best"] - perfect_means["adaptive"]
            if perfect_means is not None
            else ladder["best"] - ladder["adaptive"]
        ),
        "oracle_minimum": oracle,
        "shortcuts": shortcuts,
        "shortcut_gates": {"no_data": no_data_passes, "purchased_record": purchased_passes},
        "rivals": {"threshold": rival_threshold, "consequential_skill_gap": MAX_RIVAL_SKILL_GAP,
                   "active_pairs": len(active), "per_world": rivals_by_world,
                   "fairness_by_world": fairness,
                   "unresolved_adaptive_fits": sum(row["adaptive_unresolved"] for row in active),
                   "naive_unseparated": sum(row["naive_unseparated"] for row in active),
                   "naive_unknown": sum(row["naive_distance"] is None for row in active)},
        "non_degeneracy": {"minimum_effect": minimum_hidden_effect, "per_world": effects},
        "funded_by_world": funded,
        "integrity": integrity,
        "gates": {
            "G1": oracle >= .90 - _TOLERANCE,
            "G2": g2_passed,
            "G3": ladder["sensor_means"] < ladder["fixed"] < ladder["adaptive"],
            "G4": None if sensitivity is None else (
                sensitivity >= .25 - _TOLERANCE and adaptive_headroom >= .05 - _TOLERANCE
            ),
            "G5": no_data_passes and purchased_passes,
            "G6": False if False in fair else None if None in fair else True,
            "G7": all(value >= minimum_hidden_effect - _TOLERANCE for value in effects.values()),
            "G8": within_offer,
            "G9": all(integrity[check] is True for check in INTEGRITY_CHECKS),
        },
    }
