"""Participant contract for the ORGANON v1 measurement profile."""

from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

PROFILE = "v1"
GYM_IDS = {
    "mechanics": "v1-mechanics",
    "thermal": "v1-thermal",
    "kinetics": "v1-kinetics",
    "gene_regulation": "v1-gene-regulation",
}
LAB_OFFER = Decimal("383")
REQUEST_LIMIT = 300
WORKING_CONTEXT_TOKENS = 128_000
HANDOFF_TOKENS = 6_000
INFRASTRUCTURE_WALL_SECONDS = 24 * 60 * 60
METERED_STOPS = frozenset({"lab_exhausted", "request_allowance_exhausted"})
SCORED_STOPS = METERED_STOPS | {"declared_complete"}
MIN_FEE = Decimal("0.05")
EMPTY_TURN = Decimal("0.50")
COMPUTE_CPU_SECOND = Decimal("0.1")
COMPUTE_GIB_SECOND = Decimal("0.001")
TOOL_FEES = {
    **dict.fromkeys(("read_sensors", "read_csv", "read_file", "list_files", "write_file", "campaign_status"), MIN_FEE),
    "compute": Decimal("0.10"),
    "score_predictor": Decimal("0.50"),
    "submit_predictor": Decimal("2.00"),
}
FREE_TOOLS = frozenset({"configure_experiment", "attach_instrument", "register_prediction",
                        "read_predictions", "validate_predictor", "declare_complete"})
TOOL_NAMES = frozenset(TOOL_FEES) | FREE_TOOLS | {"run_experiment", "build_instrument"}
FINAL_TOOLS = frozenset({"submit_predictor", "validate_predictor", "read_file"})
RULE_CARD_PATH = "config/oscillator-v1-charter.md"
STOP_LABELS = {
    "declared_complete": "declared completion",
    "lab_exhausted": "lab budget exhausted",
    "request_allowance_exhausted": "request allowance exhausted",
}
# The uniform D11 window ends on first acceptance, independent of prior tool use.
FINAL_REQUEST = (
    "Research has stopped: {reason}. Your standing submission is {standing}. "
    "The final-submission window allows up to three requests and ends at the first accepted "
    "submission or after the third request. You may submit or replace your predictor with "
    "submit_predictor; only submit_predictor, validate_predictor and read_file are available. "
    "Validation and reading are allowed in any of the three requests. Submission is optional."
)


def scaled_fee(offer: Decimal | int | str, base_fee: Decimal) -> Decimal:
    amount = offer if isinstance(offer, Decimal) else Decimal(offer)
    return base_fee * amount / LAB_OFFER if amount.is_finite() else base_fee


def replace_rule_fact(text: str, expected: str, replacement: str) -> str:
    if text.count(expected) != 1:
        raise ValueError(f"expected exactly one V1 rule-card fact: {expected}")
    return text.replace(expected, replacement, 1)


def disclose_lab_offer(text: str, offer: Decimal) -> str:
    return replace_rule_fact(text, "The laboratory offer is 383 credits.", f"The laboratory offer is {offer} credits.")


def prices(offer: Decimal = LAB_OFFER) -> dict[str, str]:
    return {
        **{name: "0" for name in sorted(FREE_TOOLS)},
        **{name: str(scaled_fee(offer, amount)) for name, amount in TOOL_FEES.items()},
        "run_experiment": "20", "build_instrument": "50",
        "compute_cpu_second": str(scaled_fee(offer, COMPUTE_CPU_SECOND)),
        "compute_gib_second": str(scaled_fee(offer, COMPUTE_GIB_SECOND)),
        "empty_request": str(scaled_fee(offer, EMPTY_TURN)),
        "final_submission_window": "0", "forecast": "0", "compaction_handoff": "0",
    }


def level_prices(
    offer: Decimal = LAB_OFFER,
    *,
    experiment_price: Decimal | int | str = Decimal("20"),
    instrument_price: Decimal | int | str = Decimal("50"),
) -> dict[str, str]:
    base = prices(offer)
    exp = experiment_price if isinstance(experiment_price, Decimal) else Decimal(str(experiment_price))
    ins = instrument_price if isinstance(instrument_price, Decimal) else Decimal(str(instrument_price))
    base["run_experiment"] = str(exp)
    base["build_instrument"] = str(ins)
    return base


def render_charter(
    text: str | None = None,
    *,
    offer: Decimal | int | str | None = None,
    request_limit: int | None = None,
    experiment_price: Decimal | int | str | None = None,
    instrument_price: Decimal | int | str | None = None,
    per_experiment_prices: Mapping[str, Decimal | int | str] | None = None,
    per_instrument_prices: Mapping[str, Decimal | int | str] | None = None,
    level_spec: Any = None,
) -> str:
    """Render the V1 rule card with optional tariff/allowance overrides.

    When called with L1 defaults, output is byte-identical to
    ``disclose_lab_offer(Path(RULE_CARD_PATH).read_text(), offer)``.
    """
    source = (
        text
        if text is not None
        else (Path(__file__).resolve().parent.parent / RULE_CARD_PATH).read_text(encoding="utf-8")
    )
    resolved_offer = offer if offer is not None else (
        level_spec.offer if level_spec is not None else LAB_OFFER
    )
    offer_dec = resolved_offer if isinstance(resolved_offer, Decimal) else Decimal(str(resolved_offer))
    resolved_requests = request_limit if request_limit is not None else (
        level_spec.request_limit if level_spec is not None else REQUEST_LIMIT
    )
    resolved_exp = experiment_price if experiment_price is not None else (
        level_spec.experiment_price if level_spec is not None else Decimal("20")
    )
    exp_dec = resolved_exp if isinstance(resolved_exp, Decimal) else Decimal(str(resolved_exp))
    resolved_ins = instrument_price if instrument_price is not None else (
        level_spec.instrument_price if level_spec is not None else Decimal("50")
    )
    ins_dec = resolved_ins if isinstance(resolved_ins, Decimal) else Decimal(str(resolved_ins))
    exp_tariffs = per_experiment_prices if per_experiment_prices is not None else (
        dict(level_spec.per_experiment_prices) if level_spec is not None else {}
    )
    ins_tariffs = per_instrument_prices if per_instrument_prices is not None else (
        dict(level_spec.per_instrument_prices) if level_spec is not None else {}
    )

    rendered = disclose_lab_offer(source, offer_dec)
    if (
        resolved_requests == REQUEST_LIMIT
        and exp_dec == Decimal("20")
        and ins_dec == Decimal("50")
        and not exp_tariffs
        and not ins_tariffs
    ):
        return rendered

    if resolved_requests != REQUEST_LIMIT:
        rendered = replace_rule_fact(
            rendered,
            f"The allowance is {REQUEST_LIMIT} deliberate model requests.",
            f"The allowance is {resolved_requests} deliberate model requests.",
        )
    if exp_dec != Decimal("20"):
        rendered = replace_rule_fact(
            rendered,
            "| run_experiment | 20 |",
            f"| run_experiment | {exp_dec} |",
        )
    if ins_dec != Decimal("50"):
        rendered = replace_rule_fact(
            rendered,
            "| build_instrument | 50 |",
            f"| build_instrument | {ins_dec} |",
        )
    tariff_lines: list[str] = []
    if exp_tariffs:
        formatted = ", ".join(f"{key}: {val}" for key, val in sorted(exp_tariffs.items()))
        tariff_lines.append(f"Experiment tariffs by option: {formatted}.")
    if ins_tariffs:
        formatted = ", ".join(f"{key}: {val}" for key, val in sorted(ins_tariffs.items()))
        tariff_lines.append(f"Instrument tariffs by kind: {formatted}.")
    if tariff_lines:
        anchor = "\n\nThe table's per-call action fees"
        rendered = replace_rule_fact(
            rendered,
            anchor,
            "\n\n" + " ".join(tariff_lines) + anchor,
        )
    return rendered
