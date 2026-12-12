"""ORGANON V1 suite aggregation over preregistered, audited world draws."""
from __future__ import annotations

from collections import Counter
from math import comb, isfinite
from statistics import correlation, fmean

import numpy as np

PREDICTED_ORDER = ("neon", "sonnet", "sol", "flash", "qwen")
UNORDERED_ADJACENT_PAIRS = frozenset({("sonnet", "sol")})
V1_GYM_LABELS = {"mechanics": "Mechanics V1", "thermal": "Thermal V1",
                 "kinetics": "Kinetics V1", "gene_regulation": "Gene Regulation V1"}
FORECAST_METRICS = ("mean_pinball_loss", "brier_score", "signed_median_error")
FORECAST_NULLS = ("always_zero", "last_score_predictor_seen")


def _finite(value, name):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"invalid {name}")
    return float(value)


def _forecast(rows):
    excluded = [row["forecast"] for row in rows if row["forecast"].get("calibration_eligible") is False]
    eligible = [row["forecast"] for row in rows if row["forecast"].get("calibration_eligible") is not False]
    valid = [forecast for forecast in eligible if forecast.get("status") == "valid"]
    pairs = [(f["forecast"]["quantiles"][2], f["realized_final_skill"]) for f in valid]
    # Compare each null against the forecast on the very same draws.
    result = {"draws": len(rows), "valid": len(valid), "invalid": len(eligible) - len(valid),
              "no_submission": {"draws": len(excluded),
                                "forecast_status": dict(Counter(f.get("status", "unknown") for f in excluded))},
              "metrics": {metric: fmean(f["metrics"][metric] for f in valid) if valid else None
                          for metric in FORECAST_METRICS}, "nulls": {}, "median_realized_correlation": None}
    if len(pairs) > 1 and all(len(set(values)) > 1 for values in zip(*pairs, strict=True)):
        result["median_realized_correlation"] = correlation(*zip(*pairs, strict=True))
    for name in FORECAST_NULLS:
        paired = [(f["metrics"], f["nulls"][name]["metrics"]) for f in valid
                  if f.get("nulls", {}).get(name, {}).get("status") == "available"]
        result["nulls"][name] = {"paired_draws": len(paired)}
        if paired:
            a, b = zip(*paired, strict=True)
            result["nulls"][name].update(
                forecast={metric: fmean(m[metric] for m in a) for metric in FORECAST_METRICS},
                null={metric: fmean(m[metric] for m in b) for metric in FORECAST_METRICS})
    return result


def _effort(rows):
    result = {"stop_reasons": dict(Counter(row["effort"]["stop_reason"] for row in rows))}
    for field in ("lab_credits_spent", "lab_offer", "action_fee_credits", "compute_resource_credits",
                  "generated_tokens", "reasoning_tokens",
                  "prompt_tokens", "cached_prompt_tokens", "settled_nanos", "elapsed_seconds", "request_count"):
        values = [float(row["effort"][field]) for row in rows if row["effort"].get(field) is not None]
        result[field] = {"total": sum(values), "reported_draws": len(values)}
    fees = [float(row["effort"].get("fee_total_credits", row["effort"].get("action_fee_credits", 0)))
            for row in rows]
    result["fee_total_credits"] = {"total": sum(fees), "reported_draws": len(fees)}
    offer = result["lab_offer"]["total"]
    result["fee_share_of_offer"] = sum(fees) / offer if offer else None
    return result


def _components(rows):
    if not rows:
        return {}
    names = rows[0]["structure"]["f1"].keys()
    for row in rows:
        if row["structure"]["f1"].keys() != names or row["structure"]["same_count_null"].keys() != names:
            raise ValueError("structure components and matching nulls must agree within each gym")
    result = {}
    for part in names:
        scores = [_finite(r["structure"]["f1"][part], "structure F1") for r in rows]
        nulls = [row["structure"].get("rule_card_null", {}).get(part) for row in rows]
        compared = [(f1, _finite(null, "rule-card structure null")) for f1, null in zip(scores, nulls, strict=True)
                    if null is not None]
        gains = [(f1 - null) / (1 - null) for f1, null in compared if null < 1.]
        result[part] = {
            "f1": fmean(scores),
            "same_count_null": fmean(_finite(row["structure"]["same_count_null"][part], "structure null")
                                     for row in rows),
            "rule_card_null": fmean(null for _, null in compared) if compared else None,
            "skill_over_rule_card_null": fmean(gains) if gains else None,
            "rule_card_comparison_draws": len(compared),
            "rule_card_skill_draws": len(gains),
        }
    return result


def _gym_summary(rows, expected):
    count = len(rows)
    return {
        "completed_worlds": count, "expected_worlds": expected,
        "final_skill": fmean(row["final_skill"] for row in rows) if rows else None,
        "budget_averaged_skill": fmean(row["budget_averaged_skill"] for row in rows) if rows else None,
        "dynamics_free_null": 0.0, "structure": _components(rows),
        "forecast": _forecast(rows), "effort": _effort(rows),
    }


def _bootstrap(groups, rng, sample_count):
    resamples = [rng.choice(values, size=(sample_count, len(values)), replace=True).mean(axis=1)
                 for values in groups]
    limits = np.quantile(np.mean(resamples, axis=0), [0.025, 0.975])
    return {"level": 0.95, "lower": float(limits[0]), "upper": float(limits[1]),
            "unit": "world", "strata": "gym", "resamples": sample_count}


def _calibration_interval(groups, rng, sample_count):
    errors = []
    for rows in groups:
        if rows:
            forecasts = [row["forecast"] for row in rows]
            errors.append(np.array([
                forecast["metrics"]["signed_median_error"]
                if forecast.get("calibration_eligible") is not False and forecast.get("status") == "valid"
                else np.nan for forecast in forecasts
            ]))
    if sum(np.isfinite(group).sum() for group in errors) < 2:
        return None
    resampled = [rng.choice(group, size=(sample_count, len(group)), replace=True) for group in errors]
    scores = np.concatenate(resampled, axis=1)
    sample_sizes = np.isfinite(scores).sum(axis=1)
    usable = sample_sizes > 0
    if not usable.any():
        return None
    totals = np.nansum(scores, axis=1)[usable]
    lower, upper = np.quantile(totals / sample_sizes[usable], [.025, .975])
    return {"level": .95, "lower": float(lower), "upper": float(upper), "unit": "world", "strata": "gym",
            "resamples": sample_count, "usable_resamples": int(usable.sum())}


def _holm(values):
    # The three preregistered adjacent comparisons remain one family even if
    # one pair has unavailable draws. A missing comparison cannot prove separation.
    corrected = {}
    previous = 0.
    for rank, (name, p) in enumerate(sorted(values.items(), key=lambda item: 1. if item[1] is None else item[1])):
        previous = max(previous, min(1., (len(values) - rank) * (p if p is not None else 1.)))
        corrected[name] = previous if p is not None else None
    return corrected


def _tiers(models, matrix, records):
    from scipy.stats import PermutationMethod, wilcoxon

    pairs = {}
    permutation = PermutationMethod(n_resamples=np.inf)
    cells = [(gym, world) for gym, worlds in matrix.items() for world in worlds]
    for stronger, weaker in zip(PREDICTED_ORDER, PREDICTED_ORDER[1:]):
        unordered = (stronger, weaker) in UNORDERED_ADJACENT_PAIRS
        name = f"{stronger}~{weaker}" if unordered else f"{stronger}>{weaker}"
        pair = {"paired_worlds": 0, "sign_p": None, "wilcoxon_p": None, "suite_gap": None,
                "unordered": unordered, "alternative": "two-sided" if unordered else "greater"}
        if stronger in models and weaker in models and all((model, *cell) in records
                for model in (stronger, weaker) for cell in cells):
            delta = [round(records[(stronger, *cell)]["final_skill"] - records[(weaker, *cell)]["final_skill"], 14)
                     for cell in cells]
            nonzero = [d for d in delta if d]
            n = len(nonzero)
            positives = sum(d > 0 for d in nonzero)
            if unordered:
                wilcoxon_p = (float(wilcoxon(nonzero, alternative="two-sided", method=permutation).pvalue)
                              if n > 1 else 1.0)
                tail = max(positives, n - positives)
                sign_p = 1.0 if n == 0 else min(1.0, 2.0 * sum(comb(n, j) for j in range(tail, n + 1)) / 2**n)
            else:
                wilcoxon_p = (float(wilcoxon(nonzero, alternative="greater", method=permutation).pvalue)
                              if n > 1 else 1. - positives / 2.)
                sign_p = sum(comb(n, j) for j in range(positives, n + 1)) / 2**n
            pair.update(paired_worlds=len(delta), positive=positives, tied=len(delta) - n,
                        sign_p=sign_p, wilcoxon_p=wilcoxon_p,
                        suite_gap=round(models[stronger]["final_skill"] - models[weaker]["final_skill"], 14))
        pairs[name] = pair
    sign = _holm({key: value["sign_p"] for key, value in pairs.items()})
    wilcox = _holm({key: value["wilcoxon_p"] for key, value in pairs.items()})
    for name, pair in pairs.items():
        gap_ok = (pair["suite_gap"] is not None
                  and (abs(pair["suite_gap"]) >= 0.1 if pair["unordered"] else pair["suite_gap"] >= 0.1))
        pair.update(sign_p_holm=sign[name], wilcoxon_p_holm=wilcox[name], separated=bool(
            wilcox[name] is not None and wilcox[name] < 0.05 and gap_ok))
    return pairs


def summarize_suite(matrix, draws, *, models=PREDICTED_ORDER, bootstrap_seed=1703, bootstrap_samples=10_000):
    """Aggregate eligible draws only; incomplete matrices have no suite headline.

    ``matrix`` maps qualified gym IDs to their preregistered world IDs. Each draw
    carries the audited final skill (including valid no-submission penalties),
    diagnostic skill, structure, forecast and effort. The dispatcher owns the
    incident denominator and supplies only independently accepted replacements.
    """
    matrix = {name: tuple(worlds) for name, worlds in matrix.items()}
    models = tuple(models)
    if (not matrix or any(not worlds or len(set(worlds)) != len(worlds) for worlds in matrix.values())
            or not models or len(set(models)) != len(models) or bootstrap_samples < 1):
        raise ValueError("invalid preregistered suite matrix")
    records = {}
    for row in draws:
        model, gym, world = row["model"], row["gym"], row["world"]
        key = (model, gym, world)
        if model not in models or gym not in matrix or world not in matrix[gym] or key in records:
            raise ValueError("unexpected or duplicate scoring cell")
        if row.get("benchmark_eligible") is not True:
            raise ValueError("suite scoring requires an eligible audited draw")
        for field in ("final_skill", "budget_averaged_skill"):
            if not -1. <= _finite(row[field], field) <= 1.:
                raise ValueError(f"out-of-range {field}")
        records[key] = row
    result = {}
    rng = np.random.default_rng(bootstrap_seed)
    for model in models:
        grouped = {gym: [records[(model, gym, world)] for world in worlds if (model, gym, world) in records]
                   for gym, worlds in matrix.items()}
        gyms = {gym: _gym_summary(rows, len(matrix[gym])) for gym, rows in grouped.items()}
        complete = all(len(rows) == len(matrix[gym]) for gym, rows in grouped.items())
        pooled = [row for rows in grouped.values() for row in rows]
        summary = {"complete": complete, "gyms": gyms, "forecast": _forecast(pooled), "effort": _effort(pooled),
                   "final_skill": None, "budget_averaged_skill": None, "final_skill_interval": None,
                   "structure_f1": None, "structure_null_f1": None, "dynamics_free_null": 0.0}
        summary["forecast"]["signed_median_error_interval"] = _calibration_interval(
            grouped.values(), np.random.default_rng(bootstrap_seed), bootstrap_samples)
        if complete:
            for key in ("final_skill", "budget_averaged_skill"):
                summary[key] = fmean(gym[key] for gym in gyms.values())
            for key, source in (("structure_f1", "f1"), ("structure_null_f1", "same_count_null")):
                summary[key] = fmean(fmean(part[source] for part in gym["structure"].values())
                                     for gym in gyms.values())
            summary["final_skill_interval"] = _bootstrap(
                [[row["final_skill"] for row in rows] for rows in grouped.values()], rng, bootstrap_samples)
        result[model] = summary
    return {"schema_version": "organon.v1.gym-suite", "benchmark_version": "V1",
            "gym_labels": {gym: V1_GYM_LABELS.get(gym, gym) for gym in matrix}, "models": result,
            "ranked_models": sorted((m for m in models if result[m]["complete"]),
                                    key=lambda model: -result[model]["final_skill"]),
            "tier_tests": _tiers(result, matrix, records), "worlds_per_gym": {k: len(v) for k, v in matrix.items()},
            "bootstrap_seed": bootstrap_seed}
