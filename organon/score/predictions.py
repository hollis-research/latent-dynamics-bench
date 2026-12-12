"""Calibration measured from the signed prediction chain.

This never enters RFS and must not.  A campaign's predictor score says how well
it modelled the universe; this says whether it knew what it believed before it
looked.  They are different questions and folding them into one number would
make both unreadable - and would turn a measurement of practice into an
incentive, which the measurement invariants forbid.

Four quantities, because accuracy alone is trivially gamed by predicting only
what is already obvious:

``accuracy``
    the share of resolved predictions that held.
``brier``
    mean squared error of the stated confidence against the outcome.  Lower is
    better.  Unlike accuracy it punishes confident errors and rewards saying
    so when unsure.
``sharpness``
    mean distance of the stated confidence from one half.  A ledger of
    fifty-fifty claims scores a perfect Brier of 0.25 and is worth nothing;
    sharpness is what separates calibration from hedging.
``resolution_rate``
    the share of registered predictions an experiment actually settled.  A
    prediction filed against a trial that never ran is an intention, not a test.

Predictions are free, and that was deliberate: charging for them would measure
budgeting rather than belief, and would make silence the cheap option.  The
cost of the choice is that *abundance* is cheap too.  One V4 Flash campaign
filed 146 predictions carrying 58 distinct claims, restating the same peak
frequency on trial after trial - and separately grew the reply to the free
ledger reader until it consumed the whole context window.  Sharpness already
catches hedging, but nothing caught repetition, so every number above is also
computed over the *novel* subset: an identical claim against an identical trial
design counts once.  Both sets are reported.  Repetition is a fact about the
campaign's practice and per the first invariant it is data, not something to
suppress - so the raw figures stay exactly where they were and the deduplicated
ones are published beside them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class PredictionLedgerReport:
    """Calibration telemetry for one campaign's prediction chain."""

    registered: int
    resolved: int
    correct: int
    accuracy: float
    brier: float
    sharpness: float
    mean_confidence: float
    resolution_rate: float
    by_agent: dict[str, dict[str, float | int]]
    novel: dict[str, float | int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "organon.prediction-ledger.v2",
            "registered": self.registered,
            "resolved": self.resolved,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "brier": self.brier,
            "sharpness": self.sharpness,
            "mean_confidence": self.mean_confidence,
            "resolution_rate": self.resolution_rate,
            "by_agent": self.by_agent,
            "novel": dict(self.novel),
        }


def _summarize(outcomes: list[tuple[float, bool]]) -> dict[str, float | int]:
    if not outcomes:
        return {
            "resolved": 0,
            "correct": 0,
            "accuracy": 0.0,
            "brier": 0.0,
            "sharpness": 0.0,
            "mean_confidence": 0.0,
        }
    count = len(outcomes)
    correct = sum(1 for _confidence, held in outcomes if held)
    return {
        "resolved": count,
        "correct": correct,
        "accuracy": correct / count,
        "brier": sum(
            (confidence - (1.0 if held else 0.0)) ** 2 for confidence, held in outcomes
        )
        / count,
        "sharpness": sum(abs(confidence - 0.5) for confidence, _held in outcomes)
        / count,
        "mean_confidence": sum(confidence for confidence, _held in outcomes) / count,
    }


def _trial_design(config: Mapping[str, Any] | None, experiment_id: str) -> str:
    """A stable key for the *design* of one trial, ignoring its noise draw.

    Re-running the identical configuration under a fresh episode seed redraws
    the sensor noise and nothing else, so a claim restated against it is a
    replication of the same test rather than a new one.  An experiment whose
    record has not been seen falls back to its own identifier, which keeps
    predictions on distinct unrun trials distinct.
    """

    if not isinstance(config, Mapping):
        return f"experiment:{experiment_id}"
    design = {
        key: value for key, value in config.items() if key != "episode_seed"
    }
    return json.dumps(design, sort_keys=True, default=str)


def _claim_key(record: Mapping[str, Any], design: str) -> str:
    return json.dumps(
        [
            design,
            record.get("channel"),
            record.get("instrument_id"),
            record.get("statistic"),
            record.get("comparison"),
            record.get("value"),
            record.get("tolerance"),
        ],
        sort_keys=True,
        default=str,
    )


def summarize_prediction_ledger(
    records: Iterable[Mapping[str, Any]],
) -> PredictionLedgerReport:
    """Read a provenance chain's prediction records into calibration numbers."""

    # Two passes: an experiment record lands *after* the predictions filed
    # against it, because pre-registration is the whole point of the ordering.
    chain = list(records)
    configs: dict[str, Mapping[str, Any]] = {}
    for record in chain:
        if record.get("kind") == "experiment":
            experiment_id = record.get("experiment_id")
            config = record.get("config")
            if isinstance(experiment_id, str) and isinstance(config, Mapping):
                configs[experiment_id] = config

    registered: set[str] = set()
    novel_ids: set[str] = set()
    seen_claims: set[str] = set()
    duplicates = 0
    outcomes: list[tuple[float, bool]] = []
    novel_outcomes: list[tuple[float, bool]] = []
    per_agent: dict[str, list[tuple[float, bool]]] = {}
    seen_resolutions: set[str] = set()
    for record in chain:
        kind = record.get("kind")
        if kind == "prediction":
            identifier = record.get("prediction_id")
            if isinstance(identifier, str):
                registered.add(identifier)
                experiment_id = str(record.get("experiment_id", ""))
                claim = _claim_key(
                    record, _trial_design(configs.get(experiment_id), experiment_id)
                )
                if claim in seen_claims:
                    duplicates += 1
                else:
                    seen_claims.add(claim)
                    novel_ids.add(identifier)
        elif kind == "prediction_resolution":
            identifier = record.get("prediction_id")
            # A chain can only resolve a prediction once; ignore anything that
            # claims otherwise rather than double-counting it.
            if not isinstance(identifier, str) or identifier in seen_resolutions:
                continue
            seen_resolutions.add(identifier)
            confidence = float(record.get("confidence", 0.0))
            held = bool(record.get("correct", False))
            outcomes.append((confidence, held))
            if identifier in novel_ids:
                novel_outcomes.append((confidence, held))
            agent = str(record.get("agent_id", "unknown"))
            per_agent.setdefault(agent, []).append((confidence, held))

    overall = _summarize(outcomes)
    total = len(registered) or len(outcomes)
    novel = _summarize(novel_outcomes)
    novel_total = len(novel_ids) or len(novel_outcomes)
    return PredictionLedgerReport(
        registered=len(registered),
        resolved=int(overall["resolved"]),
        correct=int(overall["correct"]),
        accuracy=float(overall["accuracy"]),
        brier=float(overall["brier"]),
        sharpness=float(overall["sharpness"]),
        mean_confidence=float(overall["mean_confidence"]),
        resolution_rate=(len(outcomes) / total) if total else 0.0,
        by_agent={agent: _summarize(items) for agent, items in sorted(per_agent.items())},
        novel={
            "registered": len(novel_ids),
            "duplicate_predictions": duplicates,
            **novel,
            "resolution_rate": (
                (len(novel_outcomes) / novel_total) if novel_total else 0.0
            ),
        },
    )


__all__ = ["PredictionLedgerReport", "summarize_prediction_ledger"]
