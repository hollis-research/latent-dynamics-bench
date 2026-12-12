"""Frozen v0.3 oscillator rules on the existing sealed simulator substrate."""

from decimal import Decimal


PROFILE = "v0.3"
REQUEST_LIMIT = 300
INFRASTRUCTURE_WALL_SECONDS = 24 * 60 * 60
METERED_STOPS = frozenset({"lab_exhausted", "request_allowance_exhausted", "dollar_runaway_guard"})
SCORED_STOPS = METERED_STOPS | {"declared_complete"}
EMPTY_TURN = Decimal("0.50")
MIN_FEE = Decimal("0.05")

TOOL_FEES = {
    **dict.fromkeys(("read_sensors", "list_files", "read_file", "write_file", "read_csv", "post_board",
                     "read_board", "read_predictions", "verify_ledger", "credits_remaining",
                     "campaign_status"), MIN_FEE),
    "compute": Decimal("0.10"),
    "score_predictor": Decimal("0.50"),
    "submit_predictor": Decimal("2.00"),
}

STOP_LABELS = {
    "lab_exhausted": "lab budget exhausted",
    "request_allowance_exhausted": "request allowance exhausted",
    "dollar_runaway_guard": "dollar runaway guard reached",
}
FINAL_REQUEST = (
    "Research has stopped: {reason}. This is your final request. Your standing submission is {standing}. "
    "You may submit or replace your predictor now with submit_predictor; no other tools are available."
)


def prices():
    return {**{name: str(amount) for name, amount in TOOL_FEES.items()}, "empty_request": str(EMPTY_TURN)}
