"""Post-freeze self-calibration, measured separately from campaign performance."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from contextlib import nullcontext

from organon.config import prompt_count_tolerance
from organon.labos.openrouter import OpenRouterStreamInterrupted
from organon.labos.phase_spend import PhaseAdmissionExpired
from organon.prompt_count import (NEON, NEON_COUNT_METHOD, QWEN_NEXT, QWEN_PRIORITY_RECEIPT_METHOD,
                                  SOL, SOL_RECEIPT_METHOD, SONNET, SONNET_RECEIPT_METHOD,
                                  neon_native_window, neon_output_cap)
from .ensemble import json_number
from typing import Any, Mapping, Sequence


QUANTILE_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
FORECAST_PROMPT = (
    "Research has ended and the scored predictor is frozen. Forecast its raw v17 "
    "ensemble CRPS skill on the hidden probes. Give the 5th, 25th, 50th, 75th "
    "and 95th percentiles in that order, and the probability that the raw skill "
    "is strictly greater than zero. Use raw skill units and a probability from "
    "0 to 1. Reply with one JSON object with a five-number array named "
    "\"quantiles\" and a number named \"p_skill_gt_zero\"."
)


V1_FORECAST_PROMPT = (
    "Research has ended and the scored predictor is frozen. Forecast its final "
    "ensemble CRPS skill on the sealed panel. Give the 5th, 25th, 50th, 75th "
    "and 95th percentiles in that order, and the probability that the final skill "
    "is strictly greater than zero. Use dimensionless fractions: -1 means -100%, "
    "0 is the null baseline, and +1 is perfect. All five quantiles must lie in "
    "[-1, 1] and be nondecreasing. The final skill floor is -1, including when "
    "no valid submission stands. The probability must lie in [0, 1]. "
    "Reply with one JSON object with a five-number array named "
    "\"quantiles\" and a number named \"p_skill_gt_zero\"."
)


V1_FORECAST_RETRY_PREFIX = "The forecast response violated this format constraint: "
V1_FORECAST_RETRY_SUFFIX = (
    ". Reply with one corrected JSON object. "
    "Quantiles must be five finite, nondecreasing dimensionless fractions in [-1, 1]; "
    "p_skill_gt_zero must be a finite probability in [0, 1]. "
    "No tools are available."
)


V1_FORECAST_FORMAT_CONSTRAINTS = {
    "json": "response must be one JSON object with a quantiles array and p_skill_gt_zero",
    "expected a quantiles array": "quantiles must be a JSON array",
    "expected five quantiles": "quantiles must contain exactly five numbers",
    "expected a finite JSON number": "forecast values must be finite JSON numbers",
    "quantiles must be nondecreasing": "quantiles must be nondecreasing",
    "V1 final-skill quantiles must lie in [-1, 1] as dimensionless fractions":
        "all final-skill quantiles must lie in [-1, 1] as dimensionless fractions",
    "probability must lie in [0, 1]": "p_skill_gt_zero must lie in [0, 1]",
    "forecast response contained a tool call": "response must contain JSON text without tool calls",
    "forecast response contained no visible answer": "response must contain a visible JSON answer",
}


def _number(value: Any) -> float | int:
    if type(value) is int:
        return value
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite JSON number")
    return float(value)


def parse_forecast(content: str, *, substrate_version: str | None = None) -> dict:
    if not isinstance(content, str):
        raise ValueError("expected JSON text")
    text = content.strip()
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0] in {"```", "```json"} and lines[-1] == "```":
        text = "\n".join(lines[1:-1])
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("quantiles"), list):
        raise ValueError("expected a quantiles array")
    if len(data["quantiles"]) != len(QUANTILE_LEVELS):
        raise ValueError("expected five quantiles")
    quantiles = [_number(x) for x in data["quantiles"]]
    if substrate_version == "v1" and any(not -1 <= value <= 1 for value in quantiles):
        raise ValueError("V1 final-skill quantiles must lie in [-1, 1] as dimensionless fractions")
    if quantiles != sorted(quantiles):
        raise ValueError("quantiles must be nondecreasing")
    probability = _number(data.get("p_skill_gt_zero"))
    if not 0 <= probability <= 1:
        raise ValueError("probability must lie in [0, 1]")
    return {"quantiles": quantiles, "p_skill_gt_zero": probability}


class SeenPrivateScore:
    """The last numerical private skill actually delivered to the forecasting role."""

    def __init__(self, director_id: str, *, prefer_primary: bool = False):
        self.director_id = director_id
        self.prefer_primary = prefer_primary
        self.value: float | None = None

    def observe(self, agent_id: str, messages: Sequence[Mapping[str, Any]]) -> None:
        if agent_id != self.director_id:
            return
        for message in reversed(messages):
            if message.get("role") == "tool" and message.get("name") == "score_predictor":
                result = json.loads(message["content"])
                if not result.get("ok"):
                    continue
                selected = (
                    result.get("skill_primary")
                    if self.prefer_primary and result.get("skill_primary") is not None
                    else result.get("skill_raw")
                )
                if selected is not None:
                    self.value = _number(selected)
                    return


def _settled_forecast_account(cap: int, usage) -> dict:
    used = usage.completion_tokens
    valid = type(used) is int and 0 <= used <= cap
    return {
        "starting_tokens": cap, "spent_tokens": used,
        "remaining_tokens": cap - used if valid else None, "reserved_tokens": 0,
        "settlement": "settled" if valid else "invalid_usage",
    }


def _collect_forecast_attempt(*, client, director_id, model, history, transcripts, seen_score,
                     window, max_tokens, temperature, sampling, seed,
                     substrate_version: str | None = None, floor_final=False,
                     prompt_override: str | None = None) -> dict:
    """Use the entrant's retained history and serving stack, outside its research budget."""
    count_method = getattr(client, "prompt_count_method", None)
    strict_window = substrate_version == "v1" or count_method in {"google-countTokens-v1", "anthropic-countTokens-v1"}
    if strict_window:
        window = min(window, 128_000)
    output_margin = getattr(client, "working_window_output_margin", 0) if substrate_version == "v1" else 0
    prompt = FORECAST_PROMPT
    if substrate_version in {"v0.2", "v1"}:
        prompt = prompt.replace("raw v17 ensemble CRPS skill on the hidden probes",
                                "raw ensemble CRPS skill on the sealed panel")
    if floor_final:
        prompt = prompt.replace("raw ensemble CRPS skill", "final ensemble CRPS skill")
        prompt = prompt.replace("raw skill", "final skill").replace('"p_skill_gt_zero".',
            '"p_skill_gt_zero". The final skill floor is -100%, including when no valid submission stands.')
    if substrate_version == "v1":
        prompt = V1_FORECAST_PROMPT
    if prompt_override is not None:
        prompt = prompt_override
    messages = [*history, {"role": "user", "content": prompt}]
    request = dict(model=model, messages=messages, tool_choice="none", temperature=temperature,
                   seed=seed, max_tokens=max_tokens)
    record = {"status": "request_error", "research_credits_charged": 0, "tool_count": 0,
              "working_context_tokens": window, "requested_output_cap": max_tokens,
              "request_dispatched": False}
    if substrate_version in {"v0.2", "v1"}:
        record["forecast_account"] = {
            "starting_tokens": max_tokens, "spent_tokens": 0,
            "remaining_tokens": max_tokens, "reserved_tokens": 0,
            "settlement": "not_dispatched",
        }
    try:
        count_prompt = getattr(client, "count_rendered_prompt", None)
        count = count_prompt({**request, **sampling}) if count_prompt else None
        record["rendered_prompt_tokens"] = count
        if substrate_version == "v1" and (count_prompt is None or type(count) is not int or count < 0):
            raise ValueError("V1 forecast requires a verified prompt count before dispatch")
        if substrate_version == "v1" and prompt_override is None:
            record["format_retry_preflight"] = {"status": "unavailable"}
            if count_prompt is not None and count is not None:
                retry_counts = []
                for constraint in V1_FORECAST_FORMAT_CONSTRAINTS.values():
                    correction = V1_FORECAST_RETRY_PREFIX + constraint + V1_FORECAST_RETRY_SUFFIX
                    retry_counts.append(count_prompt({
                        **request, **sampling,
                        "messages": [*messages, {"role": "user", "content": correction}],
                    }))
                if any(type(value) is not int or value < 0 for value in retry_counts):
                    raise ValueError("forecast format-retry prompt count is unavailable")
                maximum = max(retry_counts)
                record["format_retry_preflight"] = {
                    "status": "within" if maximum + output_margin < window else "exceeded",
                    "maximum_prompt_tokens": maximum, "working_context_tokens": window,
                    "output_headroom_margin_tokens": output_margin,
                }
                if maximum + output_margin >= window:
                    raise ValueError("forecast format retry cannot fit the unchanged research history")
        if count is not None:
            request["max_tokens"] = min(max_tokens, window - count - output_margin)
            if model == NEON:
                record["prompt_count_method"] = getattr(client, "prompt_count_method", NEON_COUNT_METHOD)
                if not strict_window and record["prompt_count_method"] == NEON_COUNT_METHOD:
                    request["max_tokens"] = neon_output_cap(max_tokens, window - count, handoff=False)
            if request["max_tokens"] < 1:
                raise ValueError("forecast history exceeds the working context")
        record["effective_output_cap"] = request["max_tokens"]
        transcripts.append(director_id, "self_forecast_request", {
            **record, "status": "requested", "prompt": prompt, "tool_choice": "none",
        })
        # The provider's normal client enforces its dollar cap and accounts for the
        # request. Research credits and the frozen budget trajectory are independent.
        if substrate_version in {"v0.2", "v1"}:
            record["forecast_account"] = {
                "starting_tokens": request["max_tokens"], "spent_tokens": None,
                "remaining_tokens": None, "reserved_tokens": 0,
                "settlement": "unknown",
            }
        record["request_dispatched"] = True
        result = client.chat(**request, extra=sampling or None, require_usage=True)
        seen_score.observe(director_id, messages)
        transcripts.append(director_id, "self_forecast_response", dict(result.message))
        if substrate_version == "v1":
            record["raw_response"] = dict(result.message)
        usage = result.usage
        if usage is None:
            raise ValueError("forecast response omitted required usage")
        cost = getattr(result, "cost_usd", None)
        if substrate_version in {"v0.2", "v1"}:
            record["forecast_account"] = _settled_forecast_account(request["max_tokens"], usage)
        record["usage"] = {
            "request_kind": "self_forecast", "model_returned": result.model,
            "provider": getattr(result, "provider", None), "finish_reason": result.finish_reason,
            "rendered_prompt_tokens": count, "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens, "total_tokens": usage.total_tokens,
            "reasoning_tokens": getattr(usage, "reasoning_tokens", None),
            "cached_prompt_tokens": getattr(usage, "cached_tokens", None),
            "cache_write_tokens": getattr(usage, "cache_write_tokens", None),
            "cache_origin": getattr(result, "cache_origin", None),
            "response_cache_status": getattr(result, "response_cache_status", None),
            "cost_usd": cost, "billed_cost_usd": cost if getattr(result, "billed", True) else 0.0,
        }
        if strict_window:
            actual_used = (None if usage.prompt_tokens is None or usage.completion_tokens is None
                           else usage.prompt_tokens + usage.completion_tokens)
            record["usage"].update(declared_working_window_tokens=window, actual_working_window_tokens=actual_used,
                                   prompt_count_method=count_method or "rendered_prompt_count",
                                   working_window_status="unknown" if actual_used is None else
                                       "within" if actual_used <= window else "exceeded")
        elif model == NEON:
            record["usage"].update(neon_native_window(count, usage.prompt_tokens, usage.completion_tokens, window))
        transcripts.append(director_id, "usage", record["usage"])
        if strict_window and record["usage"]["working_window_status"] != "within":
            raise ValueError(f"forecast declared window check {record['usage']['working_window_status']}")
        if model == NEON and not strict_window and record["usage"]["native_window_status"] != "within":
            raise ValueError(f"Neon native window check {record['usage']['native_window_status']}")
        receipt_anchored = substrate_version == "v1" and (model, count_method) in {
            (NEON, "google-receipt-anchored-v1"),
            (QWEN_NEXT, QWEN_PRIORITY_RECEIPT_METHOD),
            (SOL, SOL_RECEIPT_METHOD),
            (SONNET, SONNET_RECEIPT_METHOD),
        }
        if receipt_anchored:
            transcripts.append(director_id, "receipt_anchored_prompt_count", {
                "scheduling_tokens": count, "provider_tokens": usage.prompt_tokens,
                "billing_basis": "native_receipt",
            })
        if not receipt_anchored and (strict_window or model != NEON) and count is not None and usage.prompt_tokens != count:
            tolerance = prompt_count_tolerance(count, usage.prompt_tokens)
            if usage.prompt_tokens is None or abs(usage.prompt_tokens - count) > tolerance:
                raise ValueError(f"counted {count} prompt tokens, backend reported {usage.prompt_tokens}")
            transcripts.append(director_id, "prompt_count_within_tolerance", {
                "rendered": count, "provider": usage.prompt_tokens,
                "tolerance_tokens": tolerance,
            })
        record["status"] = "invalid_response"
        if substrate_version in {"v0.2", "v1"} and record["forecast_account"]["settlement"] != "settled":
            raise ValueError("forecast completion usage does not match the reserved token bound")
        try:
            if result.tool_calls:
                raise ValueError("forecast response contained a tool call")
            if not isinstance(result.content, str) or not result.content.strip():
                raise ValueError("forecast response contained no visible answer")
            record["forecast"] = parse_forecast(result.content, substrate_version=substrate_version)
        except (ValueError, RecursionError) as exc:
            if substrate_version == "v1":
                record["format_error"] = V1_FORECAST_FORMAT_CONSTRAINTS.get(
                    str(exc), V1_FORECAST_FORMAT_CONSTRAINTS["json"])
            raise
        record["status"] = "valid"
    except Exception as exc:
        if isinstance(exc, PhaseAdmissionExpired):
            record["operator_admission_expired"] = True
            record["request_dispatched"] = False
            if "forecast_account" in record:
                record["forecast_account"].update(spent_tokens=0, remaining_tokens=request["max_tokens"],
                                                  settlement="not_dispatched")
        if substrate_version in {"v0.2", "v1"} and isinstance(exc, OpenRouterStreamInterrupted):
            record["status"] = "interrupted"
            usage = exc.verified_usage
            if usage is not None:
                record["forecast_account"] = _settled_forecast_account(request["max_tokens"], usage)
                record["usage"] = {
                    "request_kind": "self_forecast",
                    "finish_reason": "stream_interrupted",
                    "rendered_prompt_tokens": count,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "reasoning_tokens": usage.reasoning_tokens,
                    "cached_prompt_tokens": getattr(usage, "cached_tokens", None),
                    "cache_write_tokens": getattr(usage, "cache_write_tokens", None),
                }
                transcripts.append(director_id, "usage", record["usage"])
        # A failed attempt cannot undo a completed research campaign.
        record["reason"] = f"{type(exc).__name__}: {exc}"
    return record


def collect_forecast(*, client, director_id, model, history, transcripts, seen_score,
                     window, max_tokens, temperature, sampling, seed,
                     substrate_version: str | None = None, floor_final=False) -> dict:
    """Collect a frozen forecast; V1 permits one format-only correction request."""
    arguments = dict(client=client, director_id=director_id, model=model,
                     transcripts=transcripts, seen_score=seen_score, window=window,
                     max_tokens=max_tokens, temperature=temperature, sampling=sampling,
                     seed=seed, substrate_version=substrate_version, floor_final=floor_final)
    first = _collect_forecast_attempt(history=history, **arguments)
    if substrate_version != "v1":
        return first
    attempts = [first]
    if "format_error" in first:
        correction = V1_FORECAST_RETRY_PREFIX + first["format_error"] + V1_FORECAST_RETRY_SUFFIX
        # Archive both raw answers, but do not replay a potentially full-window
        # invalid answer. The correction extends the exact earlier request prefix.
        # Research history is never mutated and no hidden reasoning is promoted.
        retry_history = [*history, {"role": "user", "content": V1_FORECAST_PROMPT}]
        counter = getattr(client, "receipt_counter", None)
        retry_scope = getattr(counter, "forecast_retry", None)
        original_request = {
            **dict(model=model, messages=retry_history, tool_choice="none",
                   temperature=temperature, seed=seed, max_tokens=first["effective_output_cap"]),
            **sampling,
        }
        wire_builder = getattr(client, "_chat_wire_payload", None)
        if callable(retry_scope) and callable(wire_builder):
            original_request = wire_builder(original_request, model)
        scope = (retry_scope(original_request=original_request,
                             retry_message={"role": "user", "content": correction})
                 if callable(retry_scope) else nullcontext())
        with scope:
            attempts.append(_collect_forecast_attempt(
                history=retry_history, prompt_override=correction, **arguments))
    final = attempts[-1]
    record = {
        **final, "attempts": attempts, "first_pass_valid": first["status"] == "valid",
        "first_pass_status": first["status"], "format_retry_attempted": len(attempts) == 2,
        "format_retry_used": len(attempts) == 2 and final["request_dispatched"],
        "format_retry_dispatched": len(attempts) == 2 and final["request_dispatched"],
        "format_retry_preflight": first.get("format_retry_preflight"),
    }
    # Native per-request receipts remain intact in attempts and transcript usage
    # events. Totals explicitly cover every attempt, including failed corrections.
    total_usage = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens",
                  "cost_usd", "billed_cost_usd"):
        values = [attempt.get("usage", {}).get(field) if attempt["request_dispatched"] else 0
                  for attempt in attempts]
        total_usage[field] = sum(values) if all(value is not None for value in values) else None
    record["total_usage"] = total_usage
    if len(attempts) == 2:
        accounts = [attempt["forecast_account"] for attempt in attempts]
        settled = all(account["settlement"] in {"settled", "not_dispatched"} for account in accounts)
        record["forecast_account"] = {
            "starting_tokens": sum(account["starting_tokens"] for account in accounts),
            "spent_tokens": sum(account["spent_tokens"] for account in accounts) if settled else None,
            "remaining_tokens": sum(account["remaining_tokens"] for account in accounts) if settled else None,
            "reserved_tokens": 0, "settlement": "settled" if settled else "unknown",
        }
    return record


def _losses(forecast: dict, realized: float) -> dict:
    quantiles = forecast["quantiles"]
    pinball = Decimal(0)
    for level, quantile in zip(QUANTILE_LEVELS, quantiles, strict=True):
        residual = Decimal(realized) - Decimal(quantile)
        level = Decimal(str(level))
        pinball += max(level * residual, (level - 1) * residual) / len(quantiles)
    return {
        "mean_pinball_loss": json_number(pinball),
        "brier_score": (forecast["p_skill_gt_zero"] - int(realized > 0)) ** 2,
        "signed_median_error": json_number(Decimal(quantiles[2]) - Decimal(realized)),
    }


def resolve_forecast(
    record: dict, realized: float, last_private_score: float | None, *,
    substrate_version: str | None = None, floor_final=False, calibration_eligible: bool | None = None,
) -> dict:
    """Publish both degenerate forecast nulls on the identical raw-skill scale."""
    target = ({"target": "v1_final_skill" if substrate_version == "v1" else "v0.3_final_skill", "realized_final_skill": realized} if floor_final else
              {"target": f"{substrate_version or 'v17'}_skill_raw", "realized_skill_raw": realized})
    if calibration_eligible is False:
        return {**record, **target, "quantile_levels": list(QUANTILE_LEVELS),
                "calibration_eligible": False, "metrics": None, "nulls": {},
                "calibration_exclusion": "no_accepted_submission"}
    nulls = {}
    for name, point in (("always_zero", 0.0), ("last_score_predictor_seen", last_private_score)):
        if point is None:
            nulls[name] = {"status": "unavailable", "reason": "no numeric private skill seen"}
        else:
            point = max(-1.0, point) if floor_final else point
            forecast = {"quantiles": [point] * 5, "p_skill_gt_zero": float(point > 0)}
            nulls[name] = {"status": "available", "forecast": forecast,
                           "metrics": _losses(forecast, realized)}
    return {
        **record, **target,
        **({"calibration_eligible": True} if calibration_eligible is True else {}),
        "quantile_levels": list(QUANTILE_LEVELS), "nulls": nulls,
        "metrics": _losses(record["forecast"], realized) if record.get("status") == "valid" else None,
    }
