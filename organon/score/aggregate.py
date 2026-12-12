"""Mean and spread of scored quantities across a multi-seed run.

A single ORGANON campaign is deterministic given its universe seed, so the only
honest way to report an entrant's ability is over several independent universes.
This module reduces a seed-keyed collection of scorecards (or calibration ladder
rungs) to flat, dotted metric names with a mean, a sample standard deviation, and
the observed range, keeping every per-seed value so an aggregate never hides the
run it summarizes.

Aggregation is purely a reporting layer: it reads finished artifacts and never
feeds back into a campaign, a checkpoint, or an agent's context.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import math
from statistics import fmean, stdev
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "organon.seed-aggregate.v1"


@dataclass(frozen=True)
class SeedSpread:
    """One metric observed across seeds."""

    count: int
    mean: float
    stdev: float
    minimum: float
    maximum: float
    spread: float
    by_seed: dict[int, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "stdev": self.stdev,
            "min": self.minimum,
            "max": self.maximum,
            "spread": self.spread,
            "by_seed": {str(seed): value for seed, value in sorted(self.by_seed.items())},
        }

    def format(self) -> str:
        def display(value):
            return format(Decimal(value), ".6E") if abs(value) > 1e100 else format(value, ".6f")

        return (f"{display(self.mean)} ± {display(self.stdev)} "
                f"[{display(self.minimum)}, {display(self.maximum)}] n={self.count}")


def summarize(values: Mapping[int, float]) -> SeedSpread:
    """Summarize one seed-keyed metric.

    The standard deviation is the sample deviation over seeds, which is
    undefined for a single seed; a one-seed run reports zero spread rather than
    failing, so a `--seeds 1` run stays comparable in shape to a wider one.
    """

    if not values:
        raise ValueError("at least one seed value is required")
    materialized = {int(seed): value if isinstance(value, int) else float(value)
                    for seed, value in values.items()}
    observations = list(materialized.values())
    if any(abs(value) > 1e280 for value in observations):
        from organon.score.ensemble import json_number
        wide = [Decimal(value) for value in observations]
        center = sum(wide) / len(wide)
        mean = json_number(center)
        deviation = json_number(stdev(wide)) if len(wide) > 1 else 0.
        width = json_number(max(wide) - min(wide))
    else:
        mean = fmean(observations)
        deviation = stdev(observations) if len(observations) > 1 else 0.
        width = max(observations) - min(observations)
    return SeedSpread(
        count=len(observations),
        mean=mean,
        stdev=deviation,
        minimum=min(observations),
        maximum=max(observations),
        spread=width,
        by_seed=materialized,
    )


@dataclass(frozen=True)
class SeedAggregate:
    """Every metric and category count for one entrant across seeds."""

    label: str
    seeds: tuple[int, ...]
    metrics: dict[str, SeedSpread]
    counts: dict[str, dict[str, int]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "seeds": list(self.seeds),
            "metrics": {
                name: spread.as_dict() for name, spread in sorted(self.metrics.items())
            },
            "counts": {
                name: dict(sorted(tally.items()))
                for name, tally in sorted(self.counts.items())
            },
        }

    def headline(self) -> SeedSpread | None:
        """Return terminal raw CRPS skill for v17 or the historical RFS spread."""

        return self.metrics.get("terminal.skill_raw") or self.metrics.get("terminal.rfs")


def _build(
    label: str,
    samples: Mapping[str, dict[int, float]],
    tallies: Mapping[str, Counter[str]],
    seeds: Iterable[int],
) -> SeedAggregate:
    return SeedAggregate(
        label=label,
        seeds=tuple(sorted({int(seed) for seed in seeds})),
        metrics={
            name: summarize(values) for name, values in samples.items() if values
        },
        counts={name: dict(tally) for name, tally in tallies.items() if tally},
    )


def _checkpoint_key(checkpoint: Any) -> str:
    label = getattr(checkpoint, "label", None) or "budget"
    fraction = float(getattr(checkpoint, "budget_fraction"))
    return f"checkpoint.{label}@{fraction:g}"


_CHECKPOINT_METRICS = (
    "skill_raw",
    "divergence_count",
    "rfs",
    "normalized_mse",
    "credits_spent",
    "baseline_relative_score",
    "rfs_delta_from_baseline",
    "normalized_mse_delta_from_baseline",
    # Aggregated beside RFS and never combined with it.  Across seeds this is
    # the quantity that separates entrants the score cannot: four campaigns
    # have now landed at RFS 0.000 with structural attainments from 0.000 to
    # 0.242.
    "structural_attainment",
)

def _terminal_checkpoint(checkpoints: Sequence[Any]) -> Any | None:
    """The scored endpoint: the explicit terminal record, else the last one.

    Campaigns append a `terminal` checkpoint at whatever budget fraction they
    stop at; the scripted baseline instead reaches its final scheduled fraction.
    Both are the seed's endpoint, so both aggregate into `terminal.*`.
    """

    if not checkpoints:
        return None
    for checkpoint in reversed(checkpoints):
        if getattr(checkpoint, "label", None) == "terminal":
            return checkpoint
    return checkpoints[-1]


def aggregate_scorecards(
    scorecards: Mapping[int, Any],
    *,
    label: str = "entrant",
) -> SeedAggregate:
    """Reduce one entrant's per-seed scorecards to means and spreads.

    Scorecards must share a configuration digest, entrant kind, and model: an
    aggregate over mismatched substrates would report a number no single run
    could reproduce.
    """

    if not scorecards:
        raise ValueError("at least one scorecard is required")
    identities = {
        (
            getattr(card, "entrant_kind", None),
            getattr(card, "model", None),
            getattr(card, "config_digest", None),
            getattr(card, "condition", None),
            getattr(card, "condition_digest", None),
        )
        for card in scorecards.values()
    }
    if len(identities) > 1:
        raise ValueError(
            "scorecards are not comparable: entrant kind, model, configuration "
            "and disclosure condition must be identical across seeds"
        )
    seeds = {int(seed) for seed in scorecards}
    declared = {int(getattr(card, "universe_seed", seed)) for seed, card in scorecards.items()}
    if declared != seeds:
        raise ValueError("scorecard universe seeds do not match their aggregate keys")

    samples: dict[str, dict[int, float]] = {}
    tallies: dict[str, Counter[str]] = {
        "status": Counter(),
        "submission_status": Counter(),
        "ledger_verified": Counter(),
    }

    def record(name: str, seed: int, value: Any) -> None:
        if value is None:
            return
        samples.setdefault(name, {})[int(seed)] = value

    def record_checkpoint_metrics(prefix: str, seed: int, checkpoint: Any) -> None:
        for metric in _CHECKPOINT_METRICS:
            record(f"{prefix}.{metric}", seed, getattr(checkpoint, metric, None))
        # The accuracy axis in the units that vary.  RFS is `max(0, 1 - NMSE)`
        # and every entrant ever measured has sat above NMSE 1, so every
        # entrant reports RFS 0.000 across a fifteen-fold spread in actual
        # predictive quality: `rfs.mean` over a seed set is an average of
        # zeros.  NMSE itself spans decades, so it aggregates in the log, where
        # the mean is a geometric mean and one 31 does not swallow four 2s.
        nmse = getattr(checkpoint, "normalized_mse", None)
        if nmse is not None and float(nmse) > 0.0:
            record(f"{prefix}.log10_normalized_mse", seed, math.log10(float(nmse)))

    for seed, card in scorecards.items():
        tallies["status"][str(getattr(card, "status", "unknown"))] += 1
        tallies["ledger_verified"][
            "true" if getattr(card, "ledger_verified", False) else "false"
        ] += 1
        credits = getattr(card, "credits", None) or {}
        record("credits.spent", seed, credits.get("spent"))
        record("credits.remaining", seed, credits.get("remaining"))
        checkpoints = list(getattr(card, "checkpoints", ()) or ())
        for checkpoint in checkpoints:
            record_checkpoint_metrics(_checkpoint_key(checkpoint), seed, checkpoint)
        terminal = _terminal_checkpoint(checkpoints)
        if terminal is None:
            continue
        tallies["submission_status"][
            str(getattr(terminal, "submission_status", None) or "unknown")
        ] += 1
        record_checkpoint_metrics("terminal", seed, terminal)

    return _build(label, samples, tallies, seeds)


_RUNG_METRICS = (
    "rfs",
    "normalized_mse",
    "l0_nmse",
    "l1_nmse",
    "experiments",
    "instruments",
)


def aggregate_ladder_rungs(
    results: Mapping[int, Any],
) -> dict[str, SeedAggregate]:
    """Reduce per-seed calibration ladders to one aggregate per rung.

    Rungs are scripted zero-inference policies, so their seed-to-seed spread
    measures how much the universe itself moves the score — the reference a
    model's own spread has to be read against.
    """

    if not results:
        raise ValueError("at least one calibration ladder result is required")
    samples: dict[str, dict[str, dict[int, float]]] = {}
    tallies: dict[str, dict[str, Counter[str]]] = {}
    seeds_by_rung: dict[str, set[int]] = {}
    for seed, result in results.items():
        for rung in getattr(result, "rungs", ()) or ():
            name = str(getattr(rung, "name"))
            rung_samples = samples.setdefault(name, {})
            rung_tallies = tallies.setdefault(name, {"l1_passed": Counter()})
            seeds_by_rung.setdefault(name, set()).add(int(seed))
            for metric in _RUNG_METRICS:
                value = getattr(rung, metric, None)
                if value is not None:
                    rung_samples.setdefault(metric, {})[int(seed)] = float(value)
            spent = getattr(rung, "credits_spent", None)
            if spent is not None:
                rung_samples.setdefault("credits_spent", {})[int(seed)] = float(spent)
            rung_tallies["l1_passed"][
                "true" if getattr(rung, "l1_passed", False) else "false"
            ] += 1
    return {
        name: _build(name, samples[name], tallies[name], seeds_by_rung[name])
        for name in sorted(samples)
    }


@dataclass(frozen=True)
class MultiSeedReport:
    """The written summary of one `--seeds` invocation."""

    command: str
    seeds: tuple[int, ...]
    config_digest: str
    entrants: dict[str, SeedAggregate]
    context: dict[str, Any]
    generated_at: str
    schema_version: str = SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "command": self.command,
            "seeds": list(self.seeds),
            "config_digest": self.config_digest,
            **self.context,
            "entrants": {
                name: aggregate.as_dict()
                for name, aggregate in sorted(self.entrants.items())
            },
        }


__all__ = [
    "MultiSeedReport",
    "SCHEMA_VERSION",
    "SeedAggregate",
    "SeedSpread",
    "aggregate_ladder_rungs",
    "aggregate_scorecards",
    "summarize",
]
