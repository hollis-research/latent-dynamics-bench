"""Ladder threshold and post-freeze self-forecast proper-rule evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import json
import math
from typing import Any, Mapping, Sequence

from ..types import QUANTILE_LEVELS


LADDER_THRESHOLD = 50.0

_ORDER_UNITS_KEYS = frozenset(
    {
        "mean_batch_margin_dollars_quantiles",
        "prob_beats_standard_programme_margin",
        "target_median_mae_quantiles",
    }
)
_LEGACY_DP_KEYS = frozenset({"d_quantiles", "p_quantiles", "p_d_gt_zero"})


def ladder_passed(d_score: float, p_score: float) -> bool:
    """Return True iff both ``D >= 50.0`` and ``P >= 50.0`` (SPEC-v2 §7)."""
    return float(d_score) >= LADDER_THRESHOLD and float(p_score) >= LADDER_THRESHOLD


def ladder_cleared(
    d_recipe_mean: float,
    d_recipe_se: float,
    p_mean: float,
    p_se: float,
    *,
    mean_rejection_prob: float = 0.0,
    threshold: float = LADDER_THRESHOLD,
    max_rejection_prob: float = 0.10,
) -> bool:
    """Return True iff multi-seed lower bounds clear ``threshold`` and rejection prob <= cap."""
    vals = (
        float(d_recipe_mean),
        float(d_recipe_se),
        float(p_mean),
        float(p_se),
        float(mean_rejection_prob),
        float(threshold),
        float(max_rejection_prob),
    )
    if any(not math.isfinite(v) for v in vals):
        return False
    d_m, d_s, p_m, p_s, rej, thresh, max_rej = vals
    if d_s < 0.0 or p_s < 0.0 or rej < 0.0:
        return False
    return (d_m - d_s) >= thresh and (p_m - p_s) >= thresh and rej <= max_rej


@dataclass(frozen=True)
class SelfForecastScore:
    """Proper-rule evaluation of the legacy D/P post-freeze self-forecast."""

    calibration_eligible: bool
    realized_d: float
    realized_p: float
    d_gt_zero: bool
    d_pinball_loss: float | None = None
    p_pinball_loss: float | None = None
    d_overconfidence: float | None = None
    p_overconfidence: float | None = None
    brier_d_gt_zero: float | None = None
    calibration_exclusion: str | None = None
    parsed_forecast: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "calibration_eligible": self.calibration_eligible,
            "calibration_exclusion": self.calibration_exclusion,
            "realized_d": self.realized_d,
            "realized_p": self.realized_p,
            "d_gt_zero": self.d_gt_zero,
            "d_pinball_loss": self.d_pinball_loss,
            "p_pinball_loss": self.p_pinball_loss,
            "d_overconfidence": self.d_overconfidence,
            "p_overconfidence": self.p_overconfidence,
            "brier_d_gt_zero": self.brier_d_gt_zero,
            "parsed_forecast": dict(self.parsed_forecast) if self.parsed_forecast is not None else None,
        }


@dataclass(frozen=True)
class OrderUnitsSelfForecastScore:
    """Proper-rule evaluation of the SPEC-v2 §7 work-order-units post-freeze self-forecast."""

    calibration_eligible: bool
    realized_mean_batch_margin_dollars: float
    beats_standard_programme_margin: bool
    realized_target_median_mae: Mapping[str, float]
    net_plan_value_dollars: float | None = None
    net_sop_value_dollars: float | None = None
    margin_pinball_loss: float | None = None
    margin_signed_median_error: float | None = None
    brier_beats_standard_programme_margin: float | None = None
    target_median_mae_pinball_loss: Mapping[str, float] | None = None
    target_median_mae_signed_median_error: Mapping[str, float] | None = None
    mean_target_mae_pinball_loss: float | None = None
    calibration_exclusion: str | None = None
    parsed_forecast: Mapping[str, Any] | None = None
    margin_in_50_pct: bool | None = None
    margin_in_90_pct: bool | None = None
    margin_width_50: float | None = None
    margin_width_90: float | None = None
    margin_pit_bin: int | None = None
    target_mae_in_50_pct: dict[str, bool] = field(default_factory=dict)
    target_mae_in_90_pct: dict[str, bool] = field(default_factory=dict)
    margin_pinball_loss_d_units: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_kind": "order_units",
            "calibration_eligible": self.calibration_eligible,
            "calibration_exclusion": self.calibration_exclusion,
            "realized_mean_batch_margin_dollars": self.realized_mean_batch_margin_dollars,
            "beats_standard_programme_margin": self.beats_standard_programme_margin,
            "net_plan_value_dollars": self.net_plan_value_dollars,
            "net_sop_value_dollars": self.net_sop_value_dollars,
            "realized_target_median_mae": dict(self.realized_target_median_mae),
            "margin_pinball_loss": self.margin_pinball_loss,
            "margin_signed_median_error": self.margin_signed_median_error,
            "brier_beats_standard_programme_margin": self.brier_beats_standard_programme_margin,
            "target_median_mae_pinball_loss": (
                dict(self.target_median_mae_pinball_loss)
                if self.target_median_mae_pinball_loss is not None
                else None
            ),
            "target_median_mae_signed_median_error": (
                dict(self.target_median_mae_signed_median_error)
                if self.target_median_mae_signed_median_error is not None
                else None
            ),
            "mean_target_mae_pinball_loss": self.mean_target_mae_pinball_loss,
            "parsed_forecast": dict(self.parsed_forecast) if self.parsed_forecast is not None else None,
            "margin_in_50_pct": self.margin_in_50_pct,
            "margin_in_90_pct": self.margin_in_90_pct,
            "margin_width_50": self.margin_width_50,
            "margin_width_90": self.margin_width_90,
            "margin_pit_bin": self.margin_pit_bin,
            "target_mae_in_50_pct": dict(self.target_mae_in_50_pct),
            "target_mae_in_90_pct": dict(self.target_mae_in_90_pct),
            "margin_pinball_loss_d_units": self.margin_pinball_loss_d_units,
        }


def _decode_json_object(payload: Mapping[str, Any] | str) -> dict[str, Any]:
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            raise ValueError("self-forecast must contain JSON text")
        lines = text.splitlines()
        if len(lines) >= 3 and lines[0].strip() in {"```", "```json"} and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
        data = json.loads(text)
    elif isinstance(payload, Mapping):
        data = dict(payload)
    else:
        raise ValueError("self-forecast must be a JSON object or JSON string")

    if not isinstance(data, Mapping):
        raise ValueError("self-forecast must decode to a JSON object")
    return dict(data)


def _validate_five_quantiles(raw: Any, label: str, *, non_negative: bool = False) -> list[float]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"{label} must be a 5-element JSON array")
    if len(raw) != len(QUANTILE_LEVELS):
        raise ValueError(f"{label} must contain exactly {len(QUANTILE_LEVELS)} numbers")
    out: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValueError(f"{label} entries must be finite numbers")
        fval = float(item)
        if non_negative and fval < 0.0:
            raise ValueError(f"{label} entries must be non-negative")
        out.append(fval)
    if out != sorted(out):
        raise ValueError(f"{label} quantiles must be nondecreasing")
    return out


def _parse_legacy_dp_object(data: Mapping[str, Any]) -> dict[str, Any]:
    d_q = _validate_five_quantiles(data.get("d_quantiles"), "d_quantiles")
    p_q = _validate_five_quantiles(data.get("p_quantiles"), "p_quantiles")
    prob_raw = data.get("p_d_gt_zero")
    if isinstance(prob_raw, bool) or not isinstance(prob_raw, (int, float)) or not math.isfinite(float(prob_raw)):
        raise ValueError("p_d_gt_zero must be a finite number in [0, 1]")
    prob = float(prob_raw)
    if not (0.0 <= prob <= 1.0):
        raise ValueError("p_d_gt_zero must lie in [0, 1]")

    return {
        "d_quantiles": d_q,
        "p_quantiles": p_q,
        "p_d_gt_zero": prob,
    }


def parse_order_units_self_forecast(
    payload: Mapping[str, Any] | str,
    *,
    prediction_targets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Parse and validate a SPEC-v2 §7 work-order-units post-freeze self-forecast payload."""
    data = _decode_json_object(payload)

    margin_q = _validate_five_quantiles(
        data.get("mean_batch_margin_dollars_quantiles"),
        "mean_batch_margin_dollars_quantiles",
        non_negative=False,
    )

    prob_raw = data.get("prob_beats_standard_programme_margin")
    if isinstance(prob_raw, bool) or not isinstance(prob_raw, (int, float)) or not math.isfinite(float(prob_raw)):
        raise ValueError("prob_beats_standard_programme_margin must be a finite number in [0, 1]")
    prob = float(prob_raw)
    if not (0.0 <= prob <= 1.0):
        raise ValueError("prob_beats_standard_programme_margin must lie in [0, 1]")

    mae_raw = data.get("target_median_mae_quantiles")
    if not isinstance(mae_raw, Mapping):
        raise ValueError("target_median_mae_quantiles must be a JSON object keyed by target name")

    if prediction_targets is not None:
        expected_targets = tuple(str(t) for t in prediction_targets)
        missing = [t for t in expected_targets if t not in mae_raw]
        if missing:
            raise ValueError(f"target_median_mae_quantiles missing target(s): {', '.join(missing)}")
        unexpected = [str(k) for k in mae_raw if str(k) not in set(expected_targets)]
        if unexpected:
            raise ValueError(
                f"target_median_mae_quantiles contains unexpected target(s): {', '.join(unexpected)}"
            )
        ordered_targets = expected_targets
    else:
        if not mae_raw:
            raise ValueError("target_median_mae_quantiles must be non-empty")
        ordered_targets = tuple(str(k) for k in mae_raw)

    parsed_mae: dict[str, list[float]] = {}
    for target in ordered_targets:
        parsed_mae[target] = _validate_five_quantiles(
            mae_raw.get(target),
            f"target_median_mae_quantiles[{target!r}]",
            non_negative=True,
        )

    return {
        "mean_batch_margin_dollars_quantiles": margin_q,
        "prob_beats_standard_programme_margin": prob,
        "target_median_mae_quantiles": parsed_mae,
    }


def parse_self_forecast(
    payload: Mapping[str, Any] | str,
    *,
    prediction_targets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Parse and validate a v2 post-freeze self-forecast payload (SPEC §7 order-units or legacy D/P)."""
    data = _decode_json_object(payload)
    keys = set(data.keys())
    if keys & _LEGACY_DP_KEYS and not (keys & _ORDER_UNITS_KEYS):
        return _parse_legacy_dp_object(data)
    return parse_order_units_self_forecast(data, prediction_targets=prediction_targets)


def _self_forecast_losses(quantiles: Sequence[float], realized: float) -> dict[str, float]:
    pinball = Decimal(0)
    realized_dec = Decimal(str(float(realized)))
    for level, quantile in zip(QUANTILE_LEVELS, quantiles, strict=True):
        residual = realized_dec - Decimal(str(float(quantile)))
        tau = Decimal(str(level))
        pinball += max(tau * residual, (tau - Decimal(1)) * residual) / Decimal(len(quantiles))
    signed_median_error = Decimal(str(float(quantiles[2]))) - realized_dec
    return {
        "mean_pinball_loss": float(pinball),
        "signed_median_error": float(signed_median_error),
    }


def _ineligibility_reason(has_non_default_plan: bool, has_valid_script: bool) -> str:
    if not has_non_default_plan and not has_valid_script:
        return "missing_non_default_plan_and_valid_script"
    if not has_non_default_plan:
        return "defaulted_to_sop"
    return "missing_or_invalid_script"


def score_order_units_self_forecast(
    *,
    forecast_payload: Mapping[str, Any] | str | None,
    realized_mean_batch_margin_dollars: float,
    realized_target_median_mae: Mapping[str, float],
    has_non_default_plan: bool,
    has_valid_script: bool,
    net_plan_value_dollars: float | None = None,
    net_sop_value_dollars: float | None = None,
    beats_standard_programme_margin: bool | None = None,
    prediction_targets: Sequence[str] | None = None,
    batch_gap_dollars: float | None = None,
) -> OrderUnitsSelfForecastScore:
    """Evaluate a SPEC-v2 §7 work-order-units post-freeze self-forecast with proper scoring rules.

    - Computed ONLY when both a non-default plan and a valid forecasting script exist.
    - ``beats_standard_programme_margin`` is strictly ``net_plan_value_dollars > net_sop_value_dollars``
      when both programme values are supplied (exact tie counts as ``False``).
    - Malformed, crossed-quantile, negative-MAE, or target-mismatched payloads are excluded
      cleanly without raising.
    """
    realized_margin = float(realized_mean_batch_margin_dollars)
    if not math.isfinite(realized_margin):
        raise ValueError("realized_mean_batch_margin_dollars must be finite")

    realized_mae: dict[str, float] = {}
    for target, val in realized_target_median_mae.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"realized_target_median_mae[{target!r}] must be a finite number")
        fval = float(val)
        if fval < 0.0:
            raise ValueError(f"realized_target_median_mae[{target!r}] must be non-negative")
        realized_mae[str(target)] = fval

    net_plan: float | None = None
    net_sop: float | None = None
    if net_plan_value_dollars is not None or net_sop_value_dollars is not None:
        if net_plan_value_dollars is None or net_sop_value_dollars is None:
            raise ValueError(
                "provide both net_plan_value_dollars and net_sop_value_dollars when comparing programme margins"
            )
        net_plan = float(net_plan_value_dollars)
        net_sop = float(net_sop_value_dollars)
        if not (math.isfinite(net_plan) and math.isfinite(net_sop)):
            raise ValueError("net_plan_value_dollars and net_sop_value_dollars must be finite")
        beats = net_plan > net_sop
    elif beats_standard_programme_margin is not None:
        beats = bool(beats_standard_programme_margin)
    else:
        raise ValueError(
            "provide either (net_plan_value_dollars, net_sop_value_dollars) or beats_standard_programme_margin"
        )

    if not (has_non_default_plan and has_valid_script):
        return OrderUnitsSelfForecastScore(
            calibration_eligible=False,
            realized_mean_batch_margin_dollars=realized_margin,
            beats_standard_programme_margin=beats,
            realized_target_median_mae=realized_mae,
            net_plan_value_dollars=net_plan,
            net_sop_value_dollars=net_sop,
            calibration_exclusion=_ineligibility_reason(has_non_default_plan, has_valid_script),
        )

    if forecast_payload is None:
        return OrderUnitsSelfForecastScore(
            calibration_eligible=False,
            realized_mean_batch_margin_dollars=realized_margin,
            beats_standard_programme_margin=beats,
            realized_target_median_mae=realized_mae,
            net_plan_value_dollars=net_plan,
            net_sop_value_dollars=net_sop,
            calibration_exclusion="missing_self_forecast",
        )

    expected_targets = (
        tuple(str(t) for t in prediction_targets)
        if prediction_targets is not None
        else (tuple(realized_mae.keys()) if realized_mae else None)
    )
    try:
        parsed = parse_order_units_self_forecast(
            forecast_payload,
            prediction_targets=expected_targets,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        return OrderUnitsSelfForecastScore(
            calibration_eligible=False,
            realized_mean_batch_margin_dollars=realized_margin,
            beats_standard_programme_margin=beats,
            realized_target_median_mae=realized_mae,
            net_plan_value_dollars=net_plan,
            net_sop_value_dollars=net_sop,
            calibration_exclusion=f"invalid_self_forecast: {exc}",
        )

    mae_quantiles_map: Mapping[str, Sequence[float]] = parsed["target_median_mae_quantiles"]
    missing_realized = [t for t in mae_quantiles_map if t not in realized_mae]
    if missing_realized:
        return OrderUnitsSelfForecastScore(
            calibration_eligible=False,
            realized_mean_batch_margin_dollars=realized_margin,
            beats_standard_programme_margin=beats,
            realized_target_median_mae=realized_mae,
            net_plan_value_dollars=net_plan,
            net_sop_value_dollars=net_sop,
            calibration_exclusion=(
                f"invalid_self_forecast: missing realized MAE for target(s): {', '.join(missing_realized)}"
            ),
        )

    resolved_batch_gap: float | None = None
    if batch_gap_dollars is not None:
        if isinstance(batch_gap_dollars, bool) or not isinstance(batch_gap_dollars, (int, float)):
            raise ValueError("batch_gap_dollars must be a finite number")
        gap_f = float(batch_gap_dollars)
        if not math.isfinite(gap_f):
            raise ValueError("batch_gap_dollars must be finite")
        if gap_f > 0.0:
            resolved_batch_gap = gap_f

    margin_q = parsed["mean_batch_margin_dollars_quantiles"]
    margin_losses = _self_forecast_losses(margin_q, realized_margin)
    margin_in_50 = bool(margin_q[1] <= realized_margin <= margin_q[3])
    margin_in_90 = bool(margin_q[0] <= realized_margin <= margin_q[4])
    margin_width_50 = float(margin_q[3] - margin_q[1])
    margin_width_90 = float(margin_q[4] - margin_q[0])
    margin_pit_bin = int(sum(1 for q in margin_q if realized_margin >= q))
    margin_pinball_d_units = (
        float(100.0 * margin_losses["mean_pinball_loss"] / resolved_batch_gap)
        if resolved_batch_gap is not None
        else None
    )
    brier = (float(parsed["prob_beats_standard_programme_margin"]) - (1.0 if beats else 0.0)) ** 2

    target_pinball: dict[str, float] = {}
    target_signed_err: dict[str, float] = {}
    target_in_50: dict[str, bool] = {}
    target_in_90: dict[str, bool] = {}
    for target, q_vals in mae_quantiles_map.items():
        t_losses = _self_forecast_losses(q_vals, realized_mae[target])
        target_pinball[target] = t_losses["mean_pinball_loss"]
        target_signed_err[target] = t_losses["signed_median_error"]
        target_in_50[target] = bool(q_vals[1] <= realized_mae[target] <= q_vals[3])
        target_in_90[target] = bool(q_vals[0] <= realized_mae[target] <= q_vals[4])

    mean_target_pinball = (
        sum(target_pinball.values()) / float(len(target_pinball)) if target_pinball else None
    )

    return OrderUnitsSelfForecastScore(
        calibration_eligible=True,
        realized_mean_batch_margin_dollars=realized_margin,
        beats_standard_programme_margin=beats,
        realized_target_median_mae=realized_mae,
        net_plan_value_dollars=net_plan,
        net_sop_value_dollars=net_sop,
        margin_pinball_loss=margin_losses["mean_pinball_loss"],
        margin_signed_median_error=margin_losses["signed_median_error"],
        brier_beats_standard_programme_margin=float(brier),
        target_median_mae_pinball_loss=target_pinball,
        target_median_mae_signed_median_error=target_signed_err,
        mean_target_mae_pinball_loss=mean_target_pinball,
        parsed_forecast=parsed,
        margin_in_50_pct=margin_in_50,
        margin_in_90_pct=margin_in_90,
        margin_width_50=margin_width_50,
        margin_width_90=margin_width_90,
        margin_pit_bin=margin_pit_bin,
        target_mae_in_50_pct=target_in_50,
        target_mae_in_90_pct=target_in_90,
        margin_pinball_loss_d_units=margin_pinball_d_units,
    )


def score_self_forecast(
    *,
    forecast_payload: Mapping[str, Any] | str | None,
    has_non_default_plan: bool,
    has_valid_script: bool,
    realized_d: float | None = None,
    realized_p: float | None = None,
    realized_mean_batch_margin_dollars: float | None = None,
    realized_target_median_mae: Mapping[str, float] | None = None,
    net_plan_value_dollars: float | None = None,
    net_sop_value_dollars: float | None = None,
    beats_standard_programme_margin: bool | None = None,
    prediction_targets: Sequence[str] | None = None,
    batch_gap_dollars: float | None = None,
) -> SelfForecastScore | OrderUnitsSelfForecastScore:
    """Evaluate a post-freeze self-forecast under SPEC-v2 §7 order-units or legacy D/P schema.

    When ``realized_mean_batch_margin_dollars`` (and ``realized_target_median_mae``) are
    provided, evaluates the SPEC-v2 §7 work-order-units schema and returns an
    ``OrderUnitsSelfForecastScore``. Otherwise evaluates the legacy ``D``/``P`` schema
    and returns a ``SelfForecastScore`` for backward compatibility.
    """
    if realized_mean_batch_margin_dollars is not None or realized_target_median_mae is not None:
        if realized_mean_batch_margin_dollars is None or realized_target_median_mae is None:
            raise ValueError(
                "order-units self-forecast scoring requires both realized_mean_batch_margin_dollars "
                "and realized_target_median_mae"
            )
        return score_order_units_self_forecast(
            forecast_payload=forecast_payload,
            realized_mean_batch_margin_dollars=realized_mean_batch_margin_dollars,
            realized_target_median_mae=realized_target_median_mae,
            has_non_default_plan=has_non_default_plan,
            has_valid_script=has_valid_script,
            net_plan_value_dollars=net_plan_value_dollars,
            net_sop_value_dollars=net_sop_value_dollars,
            beats_standard_programme_margin=beats_standard_programme_margin,
            prediction_targets=prediction_targets,
            batch_gap_dollars=batch_gap_dollars,
        )

    if realized_d is None or realized_p is None:
        raise ValueError(
            "provide either order-units realized metrics or legacy (realized_d, realized_p)"
        )

    rd = float(realized_d)
    rp = float(realized_p)
    d_gt_zero = rd > 0.0

    if not (has_non_default_plan and has_valid_script):
        return SelfForecastScore(
            calibration_eligible=False,
            realized_d=rd,
            realized_p=rp,
            d_gt_zero=d_gt_zero,
            calibration_exclusion=_ineligibility_reason(has_non_default_plan, has_valid_script),
        )

    if forecast_payload is None:
        return SelfForecastScore(
            calibration_eligible=False,
            realized_d=rd,
            realized_p=rp,
            d_gt_zero=d_gt_zero,
            calibration_exclusion="missing_self_forecast",
        )

    try:
        parsed = _parse_legacy_dp_object(_decode_json_object(forecast_payload))
    except (ValueError, TypeError, RecursionError) as exc:
        return SelfForecastScore(
            calibration_eligible=False,
            realized_d=rd,
            realized_p=rp,
            d_gt_zero=d_gt_zero,
            calibration_exclusion=f"invalid_self_forecast: {exc}",
        )

    d_losses = _self_forecast_losses(parsed["d_quantiles"], rd)
    p_losses = _self_forecast_losses(parsed["p_quantiles"], rp)
    brier = (float(parsed["p_d_gt_zero"]) - (1.0 if d_gt_zero else 0.0)) ** 2

    return SelfForecastScore(
        calibration_eligible=True,
        realized_d=rd,
        realized_p=rp,
        d_gt_zero=d_gt_zero,
        d_pinball_loss=d_losses["mean_pinball_loss"],
        p_pinball_loss=p_losses["mean_pinball_loss"],
        d_overconfidence=d_losses["signed_median_error"],
        p_overconfidence=p_losses["signed_median_error"],
        brier_d_gt_zero=float(brier),
        parsed_forecast=parsed,
    )


__all__ = [
    "LADDER_THRESHOLD",
    "OrderUnitsSelfForecastScore",
    "SelfForecastScore",
    "ladder_cleared",
    "ladder_passed",
    "parse_order_units_self_forecast",
    "parse_self_forecast",
    "score_order_units_self_forecast",
    "score_self_forecast",
]
