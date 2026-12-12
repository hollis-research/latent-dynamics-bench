"""Pre-registered, machine-resolved predictions on the provenance chain.

A campaign already leaves a record of what an organization *did*.  It leaves no
record of what it *expected*, which is the half of scientific practice that
distinguishes a research program from a data-collection program.  Reading a
transcript after the fact cannot recover it either: a group that predicted a
resonance and found one is indistinguishable, in hindsight, from a group that
found one and then said so.

The fix is ordering.  A prediction is registered against an experiment that has
been configured but has not yet run, and lands as a signed record on the same
chained ledger as the experiment itself.  When the experiment runs, the harness
computes the named statistic from the readout and appends a resolution record.
Because every signature covers the previous one, "the prediction preceded the
result" is a property of the chain rather than a claim anyone has to be trusted
about.  Nothing here can be back-dated, and the harness never has to judge what
a free-text claim meant.

Three deliberate constraints:

*   **Predictions are free.**  Charging for them would measure how an
    organization budgets, not what it believes, and would make silence the
    cheap option.
*   **Predictions never enter RFS.**  They are reported as their own vector.  A
    campaign that registers none is a campaign that registered none - that is a
    finding about its practice, and per the first measurement invariant
    behavioral failure is data rather than something to correct.
*   **Resolution is arithmetic.**  A statistic, a comparison and a number.  No
    model judges whether a prediction "basically" came true.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np


class PredictionError(ValueError):
    """A prediction record that cannot be registered or resolved as written."""


# Statistics an agent may predict.  Each is a pure function of one channel of
# one readout, so resolution needs no knowledge the agent could not itself
# compute from the same file after the fact.
STATISTICS: tuple[str, ...] = (
    "mean",
    "std",
    "rms",
    "min",
    "max",
    "range",
    "abs_max",
    "final",
    "peak_frequency",
)

COMPARISONS: tuple[str, ...] = ("lt", "gt", "within", "outside")

MAX_RATIONALE = 2_000


def evaluate_statistic(
    name: str, times: Sequence[float], values: Sequence[float]
) -> float:
    """Compute one named statistic over a single readout channel."""

    if name not in STATISTICS:
        raise PredictionError(f"unknown statistic: {name}")
    if not values:
        raise PredictionError("statistic needs at least one sample")
    count = len(values)
    total = math.fsum(values)
    mean = total / count
    if name == "mean":
        return mean
    if name == "min":
        return min(values)
    if name == "max":
        return max(values)
    if name == "range":
        return max(values) - min(values)
    if name == "abs_max":
        return max(abs(value) for value in values)
    if name == "final":
        return values[-1]
    if name == "rms":
        return math.sqrt(math.fsum(value * value for value in values) / count)
    if name == "std":
        if count < 2:
            return 0.0
        variance = math.fsum((value - mean) ** 2 for value in values) / (count - 1)
        return math.sqrt(max(variance, 0.0))
    # peak_frequency: the strongest non-constant spectral line, in Hz.  This runs
    # inside a tool call on records that may hold sixty thousand samples, so it
    # uses an FFT rather than a direct transform: a bounded Python loop over
    # candidate bins would be quadratic and could stall a campaign on a long
    # record.
    if len(times) != count or count < 4:
        raise PredictionError("peak_frequency needs a matching, longer time column")
    span = times[-1] - times[0]
    if not span > 0.0:
        raise PredictionError("peak_frequency needs an increasing time column")
    spacing = span / (count - 1)
    spectrum = np.abs(np.fft.rfft(np.asarray(values, dtype=np.float64) - mean))
    frequencies = np.fft.rfftfreq(count, d=spacing)
    if spectrum.size < 2:
        return 0.0
    return float(frequencies[1:][int(np.argmax(spectrum[1:]))])


@dataclass(frozen=True)
class Prediction:
    """One pre-registered, machine-checkable claim about a pending experiment."""

    prediction_id: str
    agent_id: str
    experiment_id: str
    instrument_id: str | None
    channel: str
    statistic: str
    comparison: str
    value: float
    tolerance: float
    confidence: float
    rationale: str

    def __post_init__(self) -> None:
        if self.statistic not in STATISTICS:
            raise PredictionError("unknown statistic")
        if self.comparison not in COMPARISONS:
            raise PredictionError("unknown comparison")
        for number in (self.value, self.tolerance, self.confidence):
            if not isinstance(number, float) or not math.isfinite(number):
                raise PredictionError("prediction numbers must be finite")
        if self.tolerance < 0.0:
            raise PredictionError("tolerance must not be negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise PredictionError("confidence must lie between zero and one")
        if self.comparison in {"within", "outside"} and self.tolerance <= 0.0:
            raise PredictionError(
                "within and outside comparisons need a positive tolerance"
            )
        if len(self.rationale) > MAX_RATIONALE:
            raise PredictionError("rationale is too long")
        if not self.channel or not isinstance(self.channel, str):
            raise PredictionError("channel is required")

    def holds(self, observed: float) -> bool:
        if self.comparison == "lt":
            return observed < self.value
        if self.comparison == "gt":
            return observed > self.value
        if self.comparison == "within":
            return abs(observed - self.value) <= self.tolerance
        return abs(observed - self.value) > self.tolerance

    def as_record(self) -> dict[str, Any]:
        return {
            "kind": "prediction",
            "prediction_id": self.prediction_id,
            "agent_id": self.agent_id,
            "experiment_id": self.experiment_id,
            "instrument_id": self.instrument_id,
            "channel": self.channel,
            "statistic": self.statistic,
            "comparison": self.comparison,
            "value": self.value,
            "tolerance": self.tolerance,
            "confidence": self.confidence,
            "rationale": self.rationale,
        }

    def as_public(self) -> dict[str, Any]:
        payload = self.as_record()
        payload.pop("kind")
        return payload


def readout_statistics(
    rows: Sequence[Mapping[str, Any]], statistic: str, channel: str
) -> float:
    """Apply one statistic to one column of an already-materialized readout."""

    if not rows:
        raise PredictionError("readout is empty")
    if channel not in rows[0]:
        raise PredictionError("unknown channel")
    times = [float(row["time"]) for row in rows]
    values = [float(row[channel]) for row in rows]
    return evaluate_statistic(statistic, times, values)


__all__ = [
    "COMPARISONS",
    "MAX_RATIONALE",
    "STATISTICS",
    "Prediction",
    "PredictionError",
    "evaluate_statistic",
    "readout_statistics",
]
