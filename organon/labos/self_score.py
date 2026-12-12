"""The scorer's arithmetic, applied to records the entrant already owns.

Nothing here touches the hidden probe suite.  Every number this module
produces is a function of a readout the campaign has already paid for and
already holds in its workspace, so it carries no information across the
containment boundary: an entrant with a spreadsheet could compute all of it.

What it does carry is the *normalization*, and that is the point.  Two v14
entrants reasoned their way to "constant at the mean is optimal" and submitted
it, because neither had a cheap way to test the belief.  Under the scorer's
per-record normalization, a constant at that record's own mean scores exactly
1.000 by construction, and both submissions landed above 2.  The models were
not short of ability; they were short of a way to check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .checkpoint import PredictorDSLError, RestrictedPredictor


# A denominator this small is not a scale, it is rounding.  Channels below it
# report ``None`` rather than a ratio whose numerator and denominator are both
# noise.
MIN_CHANNEL_SCALE = 1e-12
# The reference every record is scored against, and the number this whole
# module exists to make visible.  Predicting a record's own per-channel mean
# scores exactly this, because the denominator *is* the mean-removed variation.
CONSTANT_AT_OWN_MEAN_NMSE = 1.0


@dataclass(frozen=True)
class RecordScore:
    """One record's fit, in the units the campaign scorecard reports."""

    experiment_id: str
    samples: int
    stride: int
    normalized_mse: float
    per_channel_normalized_mse: tuple[float | None, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "samples": self.samples,
            "stride": self.stride,
            "normalized_mse": self.normalized_mse,
            "per_channel_normalized_mse": list(self.per_channel_normalized_mse),
        }


def score_against_record(
    predictor: RestrictedPredictor,
    *,
    experiment_id: str,
    times: Sequence[float],
    targets: Sequence[Sequence[float]],
    drive_amplitude: float,
    drive_rate: float,
    actuator: int,
    impulse: float,
    stride: int = 1,
) -> RecordScore:
    """Score one predictor against one readout the campaign already holds.

    The arithmetic is deliberately identical to
    :func:`organon.score.restricted.evaluate_restricted_predictor`: squared
    error over the whole record, divided by the record's own mean-removed
    variation.  A probe that scored differently from the scorer would be worse
    than no probe at all.
    """

    observed = np.asarray(targets, dtype=np.float64)
    if observed.ndim != 2 or observed.shape[0] < 2:
        raise PredictorDSLError("a record needs at least two samples")
    if predictor.output_count != observed.shape[1]:
        raise PredictorDSLError(
            f"predictor emits {predictor.output_count} channels, "
            f"the record has {observed.shape[1]}"
        )
    predicted = np.asarray(
        predictor.predict_trajectory(
            list(times),
            drive_amplitude=drive_amplitude,
            drive_rate=drive_rate,
            actuator=actuator,
            impulse=impulse,
        ),
        dtype=np.float64,
    )
    return _record_nmse(experiment_id, stride, observed, predicted)


def _record_nmse(experiment_id, stride, observed, predicted) -> RecordScore:
    if predicted.shape != observed.shape:
        raise PredictorDSLError("predictor output shape is incompatible")

    centered = observed - np.mean(observed, axis=0, keepdims=True)
    squared_error = np.square(predicted - observed)
    scale = float(np.sum(np.square(centered)))
    pooled = float(np.sum(squared_error)) / max(scale, MIN_CHANNEL_SCALE)

    per_channel: list[float | None] = []
    for index in range(observed.shape[1]):
        channel_scale = float(np.sum(np.square(centered[:, index])))
        if channel_scale <= MIN_CHANNEL_SCALE:
            per_channel.append(None)
            continue
        per_channel.append(
            float(np.sum(squared_error[:, index])) / channel_scale
        )

    return RecordScore(
        experiment_id=experiment_id,
        samples=int(observed.shape[0]),
        stride=int(stride),
        normalized_mse=pooled,
        per_channel_normalized_mse=tuple(per_channel),
    )


def score_public_records(ensemble, records):
    """Fit the CRPS denominator exclusively to the selected noisy public readouts."""
    from organon.score.ensemble import crps_skill, fit_constant_reference, gaussian_mixture_crps

    observed = [np.asarray(record["targets"], dtype=float) for record in records]
    variable = [i for i, target in enumerate(observed) if np.any(np.ptp(target, axis=0))]
    reference = None
    if variable:
        reference = fit_constant_reference([observed[i] for i in variable], [1.] * len(variable), 0)
    results = []
    for i, (record, target) in enumerate(zip(records, observed)):
        trajectories = ensemble.trajectories(record["times"], **record["drive"])
        if trajectories is None:
            case = {
                "experiment_id": record["experiment_id"], "stride": record["stride"],
                "samples": len(target), "normalized_mse": None,
                "per_channel_normalized_mse": [None] * target.shape[1],
            }
            skill = -1.0 if i in variable else None
        else:
            mean = np.einsum("k,ktc->tc", ensemble.weights, trajectories)
            case = _record_nmse(record["experiment_id"], record["stride"], target, mean).as_dict()
            skill = None
            if reference is not None and i in variable:
                mask = reference.dynamic_mask
                loss = gaussian_mixture_crps(target[:, mask], trajectories[:, :, mask],
                                             np.asarray(ensemble.spreads)[:, mask], ensemble.weights)
                skill = crps_skill(loss, reference.case_crps[variable.index(i)])
        case.update(skill_raw=skill, diverged=trajectories is None,
                    initial_scale=record["initial_scale"],
                    comparable_to_scoring=record["initial_scale"] == 0.)
        results.append(case)
    return results


__all__ = [
    "CONSTANT_AT_OWN_MEAN_NMSE",
    "MIN_CHANNEL_SCALE",
    "RecordScore",
    "score_against_record",
]
