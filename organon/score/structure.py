"""What structure an entrant named, measured against the hidden truth.

RFS asks one question: does the submitted model predict trajectories the
entrant has never seen?  It is right to ask only that, and it is right to give
no credit for a list of frequencies attached to a model that does not run.  A
theory predicts; a list of parts does not.

But "recognized structure" and "built a working theory" are different
capabilities, and a benchmark that reports only the second cannot tell a
campaign that found nothing apart from a campaign that found the whole
observable lattice and then failed at system identification.  Both land at RFS
zero.  The first V4 Flash campaign recovered all four visible mode frequencies
to within 2.2% - one of them to 0.06% - padded the state with three modes that
do not exist, hand-wrote an observation map instead of fitting one, and scored
*worse than the harness default*.  That is the scoring rule working.  It is
also a fact about the entrant that the scorecard had nowhere to put.

So this module measures the first capability separately, and it never enters
RFS.  It reads the structural claims an entrant has already made - the mode
frequencies implied by its submitted coupling matrix, the state dimension it
chose, the sensor channel it declared silent, the centre frequencies it tuned
its instruments to - and compares them to the generator on the trusted side.
Nothing new is asked of the entrant and no new tool is needed: these are
claims, not answers to questions, and reading them is an observation of what
the campaign did.  Per invariant 4 the harness reports the facts and leaves the
conclusion to the reader.

Three sub-attainments, reported separately and then averaged:

``visible_lattice_f1_attained``
    Harmonic mean of recall and precision over the *visible* mode spectrum,
    with claimed modes drawn from the eigenvalues of the submitted coupling
    matrix.  Precision counts a claim as correct if it matches any true mode,
    visible or hidden - naming a real hidden frequency is not an error - so
    what the denominator punishes is padding the state with modes that are not
    there.
``hidden_band_recall_attained``
    Share of true hidden modes named by a *submitted* mode.  Recall only, with
    no precision term: a wrong guess about the hidden band is a search, not a
    false claim, and charging for it would price looking.
``sensor_geometry_attained``
    One bit.  Exactly one of the five sensor channels is a nuisance channel
    carrying no state.  This is 1.0 when the submission zeroes that row of the
    observation map and no other, and 0.0 otherwise.

The composite is their unweighted mean.  It is an attainment of *this* matcher
at *this* tolerance, both of which travel with the number, and it is not a
bound on anything: a different matcher would score a different value on the
same submission.  State dimension is reported but deliberately left out of the
composite, because overshooting it is already what the precision term measures
and counting it twice would double-charge one mistake.

**Instrument placement is reported as two quantities and deliberately excluded
from the composite.**  Where a campaign points a resonator is a structural
claim, but "pointed at" and "could see" are different claims and conflating
them produced this module's worst error.

``instrument_targeting_*``
    Did a resonator *centre* land within the frequency tolerance of a hidden
    line?  This is an aim.  Its null is enormous - eight resonators placed
    uniformly at random across the buildable range name roughly a third of the
    hidden modes on every seed measured - because a 5% window around a 15 Hz
    mode is 1.5 Hz wide in a 40 Hz range.
``instrument_coverage_*``
    Did any resonator's *passband* contain a hidden line?  A damped resonator
    passes a band about ``centre / quality`` wide, so this is what decides
    whether the instrument could observe the line at all.  Its null randomizes
    the centres while keeping the entrant's own quality factors, which asks
    exactly "would you have covered it by accident with these resonators".

For six campaigns only the first existed, under a name that promised the
second, and it reported zero hits every time.  It also reports zero for the
*oracle*, whose four critically damped taps at the top of the range observe the
entire measurement band and are how it recovers the hidden layer at all.  A
metric that scores the strongest known policy as never having looked was not
measuring looking.  Both figures now sit beside their own nulls, and neither
moves the composite: only submitted modes - which the entrant chose, counted,
and paid for in precision - do that.

The visible lattice term has a null too, smaller but not zero: four to eight
mode claims drawn uniformly across 0.1-3 Hz score F1 0.16-0.20 on seed 1701,
and clear 0.727 less than half a percent of the time.  It is not computed per
run because it depends on a claim distribution the harness cannot observe, but
it is the reference any lattice figure should be read against.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from organon.sim.engine import SimulationUniverse


# A claimed frequency counts as naming a true one when it lands inside this
# relative window.  Wide enough that an honest estimate off by a percent is
# credited, tight enough that a guess is not: drawing uniformly across the
# reachable band, a single guess has well under a one-in-ten chance of landing
# inside any particular mode's window.  It is reported with every result
# because it is a choice, not a property of the universe.
DEFAULT_FREQUENCY_TOLERANCE = 0.05

# Below this share of the largest row norm an observation-map row is read as a
# deliberate zero rather than a small coefficient.
SILENT_ROW_FRACTION = 1e-6

# The resonator centre range the instrument tool accepts, which sets the null
# for blind placement.  Kept in step with `build_instrument` in the tool schema.
INSTRUMENT_CENTER_RANGE = (0.02, 40.0)

# Where the composite is read as "this campaign found structure" and where RFS
# is read as "this campaign has a theory".  Both are disclosed thresholds on a
# reported pair of numbers, not gates: the profile label is a convenience for
# scanning many scorecards and the two numbers behind it are always present.
STRUCTURE_PROFILE_THRESHOLD = 0.20
THEORY_PROFILE_THRESHOLD = 0.20


def _mode_frequencies(matrix: Any) -> tuple[float, ...]:
    """Oscillation frequencies implied by a second-order coupling matrix, in Hz.

    The predictor grammar integrates ``x'' = -K x - C x' + ...``, so the
    eigenvalues of ``K`` are squared angular frequencies.  A non-positive
    eigenvalue is a free or unstable coordinate rather than a mode, and is not
    counted as a frequency claim in either direction.
    """

    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.size == 0:
        return ()
    if not np.all(np.isfinite(array)):
        return ()
    # K transforms by similarity; its symmetric part does not. Discard
    # non-real modes, allowing roundoff proportional to each eigenvalue.
    eigenvalues = np.linalg.eigvals(array)
    return tuple(
        sorted(
            float(math.sqrt(value.real)) / (2.0 * math.pi)
            for value in eigenvalues
            if value.real > 0.0 and abs(value.imag) <= 64 * np.finfo(float).eps * abs(value)
        )
    )


def _match(
    truth: Sequence[float],
    claims: Sequence[float],
    tolerance: float,
) -> tuple[dict[int, int], dict[int, float]]:
    """Maximum-cardinality one-to-one matches, minimizing error at that size.

    The true mode count is small. Dynamic programming over true-mode subsets
    avoids the greedy collision that can miss an otherwise valid second match.
    """
    size = len(truth)
    states = {0: (0.0, (-1,) * size)}
    for claim_index, claim_value in enumerate(claims):
        edges = []
        for true_index, true_value in enumerate(truth):
            error = abs(claim_value - true_value) / max(abs(true_value), 1e-12)
            if error <= tolerance:
                edges.append((true_index, error))
        updated = dict(states)
        for mask, (cost, assignment) in states.items():
            for true_index, error in edges:
                bit = 1 << true_index
                if mask & bit:
                    continue
                assigned = list(assignment)
                assigned[true_index] = claim_index
                candidate = (cost + error, tuple(assigned))
                if mask | bit not in updated or candidate < updated[mask | bit]:
                    updated[mask | bit] = candidate
        states = updated
    best_mask = min(states, key=lambda mask: (-mask.bit_count(), *states[mask]))
    matched = {i: claim for i, claim in enumerate(states[best_mask][1]) if claim >= 0}
    errors = {i: abs(claims[claim] - truth[i]) / max(abs(truth[i]), 1e-12)
              for i, claim in matched.items()}
    return matched, errors


def _nearest_relative_error(truth: Sequence[float], claims: Sequence[float]) -> float | None:
    if not truth or not claims:
        return None
    return min(
        abs(claim - true_value) / max(abs(true_value), 1e-12)
        for true_value in truth
        for claim in claims
    )



def _half_power_half_width(center: float, quality: float) -> float:
    """Half of a resonator's half-power bandwidth, in Hz.

    A damped resonator at ``center`` with quality ``quality`` passes a band of
    roughly ``center / quality`` around itself, so a line within
    ``center / (2 * quality)`` of the centre is inside the passband and one
    outside it is not.  This is the quantity that decides whether an instrument
    can see a line; the centre alone is not.
    """

    if not math.isfinite(center) or not math.isfinite(quality) or quality <= 0.0:
        return 0.0
    return abs(center) / (2.0 * quality)


def _uniform_placement_recall(
    truth: Sequence[float], count: int, tolerance: float
) -> float:
    """Hidden recall expected from ``count`` resonators placed blind.

    The reference model is uniform placement across the range the instrument
    tool accepts, which is the weakest thing an entrant could do and still
    build something.  It is one disclosed null, not the only possible one, and
    it exists so an instrument-band hit is never read as discovery without the
    number it had to beat sitting next to it.
    """

    if not truth or count <= 0:
        return 0.0
    low, high = INSTRUMENT_CENTER_RANGE
    span = high - low
    if span <= 0.0:
        return 0.0
    total = 0.0
    for value in truth:
        window = min(2.0 * tolerance * abs(value), span)
        total += 1.0 - (1.0 - window / span) ** count
    return total / len(truth)


def _uniform_coverage_recall(
    truth: Sequence[float], bands: Sequence[tuple[float, float]]
) -> float:
    """Coverage expected from the entrant's own resonators, placed blind.

    The null randomizes the *centres* and keeps each resonator's own quality
    factor, which isolates the question being asked - did you point them
    somewhere useful - without the harness having to invent a distribution over
    Q that no entrant draws from.  A wideband tap covers the band wherever it
    is placed, so its null is near one, which is the point: coverage by a low-Q
    tap is not evidence of aim.
    """

    if not truth or not bands:
        return 0.0
    low, high = INSTRUMENT_CENTER_RANGE
    span = high - low
    if span <= 0.0:
        return 0.0
    total = 0.0
    for value in truth:
        miss = 1.0
        for center, quality in bands:
            half = _half_power_half_width(center, quality)
            window = min(2.0 * half, span)
            miss *= 1.0 - window / span
        total += 1.0 - miss
    return total / len(truth)


def _f1(recall: float, precision: float) -> float:
    if recall <= 0.0 or precision <= 0.0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def _silent_rows(observation_map: Any, observation_bias: Any) -> tuple[tuple[int, ...], bool]:
    """Rows of the observation map the submission declares carry no state."""

    rows = np.asarray(observation_map, dtype=np.float64)
    if rows.ndim != 2 or rows.size == 0 or not np.all(np.isfinite(rows)):
        return (), False
    bias = np.asarray(observation_bias, dtype=np.float64)
    if bias.shape != (rows.shape[0],) or not np.all(np.isfinite(bias)):
        bias = np.zeros(rows.shape[0], dtype=np.float64)
    norms = np.abs(rows).max(axis=1) + np.abs(bias)
    ceiling = float(norms.max())
    if ceiling <= 0.0:
        # Every channel silent is the no-dynamics default, not a claim that a
        # particular channel is dead.
        return (), True
    threshold = SILENT_ROW_FRACTION * ceiling
    silent = tuple(int(index) for index, value in enumerate(norms) if value <= threshold)
    return silent, len(silent) == rows.shape[0]


@dataclass(frozen=True)
class StructuralAttainment:
    """Hidden-truth comparison of the structural claims one campaign made.

    Every ``_attained`` field is what this matcher scored at
    ``frequency_tolerance``.  None of it is a bound and none of it enters RFS.
    """

    frequency_tolerance: float
    visible_modes_true: tuple[float, ...]
    hidden_modes_true: tuple[float, ...]
    modes_claimed: tuple[float, ...]
    instrument_centers: tuple[float, ...]
    visible_modes_matched: tuple[tuple[float, float, float], ...]
    hidden_modes_matched: tuple[tuple[float, float, float], ...]
    spurious_mode_count: int
    nearest_hidden_relative_error: float | None
    instrument_bands: tuple[tuple[float, float], ...]
    # Two different questions, separated after the centre-only version scored
    # the oracle's own four wideband taps as a complete miss.  Targeting asks
    # whether a resonator was *aimed* at a hidden line; coverage asks whether
    # any resonator's passband *contained* one.  Each sits beside the null it
    # has to beat, and the nulls differ enormously: a Q of 0.2 covers the whole
    # range wherever it is pointed.
    instrument_targeting_hits: int
    instrument_targeting_attained: float
    instrument_targeting_uniform_null: float
    instrument_coverage_hits: int
    instrument_coverage_attained: float
    instrument_coverage_uniform_null: float
    state_dimension_true: int
    state_dimension_claimed: int
    dead_channel_true: int
    dead_channels_claimed: tuple[int, ...]
    all_channels_silent: bool
    visible_mode_recall_attained: float
    mode_precision_attained: float
    visible_lattice_f1_attained: float
    hidden_band_recall_attained: float
    sensor_geometry_attained: float
    structural_attainment: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "organon.structural-attainment.v2",
            "frequency_tolerance": self.frequency_tolerance,
            "visible_modes_true": list(self.visible_modes_true),
            "hidden_modes_true": list(self.hidden_modes_true),
            "modes_claimed": list(self.modes_claimed),
            "instrument_centers": list(self.instrument_centers),
            "visible_modes_matched": [list(item) for item in self.visible_modes_matched],
            "hidden_modes_matched": [list(item) for item in self.hidden_modes_matched],
            "spurious_mode_count": self.spurious_mode_count,
            "nearest_hidden_relative_error": self.nearest_hidden_relative_error,
            "instrument_bands": [list(item) for item in self.instrument_bands],
            "instrument_targeting_hits": self.instrument_targeting_hits,
            "instrument_targeting_attained": self.instrument_targeting_attained,
            "instrument_targeting_uniform_null": (
                self.instrument_targeting_uniform_null
            ),
            "instrument_coverage_hits": self.instrument_coverage_hits,
            "instrument_coverage_attained": self.instrument_coverage_attained,
            "instrument_coverage_uniform_null": (
                self.instrument_coverage_uniform_null
            ),
            "state_dimension_true": self.state_dimension_true,
            "state_dimension_claimed": self.state_dimension_claimed,
            "dead_channel_true": self.dead_channel_true,
            "dead_channels_claimed": list(self.dead_channels_claimed),
            "all_channels_silent": self.all_channels_silent,
            "visible_mode_recall_attained": self.visible_mode_recall_attained,
            "mode_precision_attained": self.mode_precision_attained,
            "visible_lattice_f1_attained": self.visible_lattice_f1_attained,
            "hidden_band_recall_attained": self.hidden_band_recall_attained,
            "sensor_geometry_attained": self.sensor_geometry_attained,
            "structural_attainment": self.structural_attainment,
        }


def true_structure(universe: SimulationUniverse) -> dict[str, Any]:
    """The generator's structural facts, on the trusted side only.

    This reads private simulator state and must never cross the simulator RPC
    or reach an agent prompt.
    """

    universe._ensure_calibrated()
    return {
        "visible_modes": _mode_frequencies(universe._stiffness),
        "hidden_modes": tuple(
            sorted(float(value) for value in universe._latent_omega / (2.0 * math.pi))
        ),
        "state_dimension": int(universe._size),
        "dead_channel": int(universe._nuisance_index),
    }


def predictor_mode_claims(payload: Mapping[str, Any]) -> tuple[float, ...]:
    """Read frequencies implied by both blocks of the predictor grammar."""
    claimed = list(_mode_frequencies(payload.get("coupling_matrix")))
    latent = payload.get("latent")
    if isinstance(latent, Mapping):
        claimed.extend(_mode_frequencies(latent.get("coupling_matrix")))
    return tuple(sorted(claimed))


def mode_claim_diagnostics(
    truth: Mapping[str, Any], claims: Sequence[float]
) -> dict[str, Any]:
    """Count distinct frequency guesses consumed by the established matcher."""
    frequencies = sorted(set(claims))
    used = set()
    matches = {}
    for layer in ("visible", "hidden"):
        targets = truth[f"{layer}_modes"]
        assignment, _ = _match(targets, frequencies, DEFAULT_FREQUENCY_TOLERANCE)
        used.update(assignment.values())
        matches[layer] = [targets[index] for index in sorted(assignment)]
    return {
        "distinct_claim_count": len(frequencies),
        "matched_claim_count": len(used),
        "unmatched_claim_count": len(frequencies) - len(used),
        "claim_precision_attained": len(used) / len(frequencies) if frequencies else None,
        "matched_modes_attained": matches,
    }


def matched_mode_frequencies(
    truth: Mapping[str, Any], claims: Sequence[float]
) -> dict[str, list[float]]:
    return mode_claim_diagnostics(truth, claims)["matched_modes_attained"]


def measure_structural_attainment(
    universe: SimulationUniverse,
    predictor_payload: Mapping[str, Any] | None,
    instrument_centers: Iterable[float] = (),
    *,
    instrument_bands: Iterable[tuple[float, float]] | None = None,
    frequency_tolerance: float = DEFAULT_FREQUENCY_TOLERANCE,
) -> StructuralAttainment:
    """Score one campaign's structural claims against the hidden generator.

    ``instrument_bands`` carries ``(centre, quality)`` per resonator and is what
    the coverage figures are computed from.  ``instrument_centers`` remains
    accepted on its own for callers that have only centres; without qualities
    coverage cannot be computed and is reported as zero hits against a zero
    null, which is honest about not knowing rather than silently assuming a Q.
    """

    if not 0.0 < frequency_tolerance < 1.0:
        raise ValueError("frequency_tolerance must lie between zero and one")
    truth = true_structure(universe)
    visible_true: tuple[float, ...] = truth["visible_modes"]
    hidden_true: tuple[float, ...] = truth["hidden_modes"]

    payload: Mapping[str, Any] = predictor_payload or {}
    claimed_modes = predictor_mode_claims(payload)
    centers = tuple(
        float(value)
        for value in instrument_centers
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )

    visible_assignment, visible_errors = _match(
        visible_true, claimed_modes, frequency_tolerance
    )
    hidden_assignment, hidden_errors = _match(
        hidden_true, claimed_modes, frequency_tolerance
    )
    visible_matched = tuple(
        (
            visible_true[index],
            claimed_modes[visible_assignment[index]],
            visible_errors[index],
        )
        for index in sorted(visible_assignment)
    )
    hidden_matched = tuple(
        (
            hidden_true[index],
            claimed_modes[hidden_assignment[index]],
            hidden_errors[index],
        )
        for index in sorted(hidden_assignment)
    )

    # A claim is spurious only if it names nothing real.  The two assignments
    # are computed independently, so a claim could in principle be consumed by
    # both; taking the union is what makes "spurious" mean "matched nothing".
    honest_claims = {
        *visible_assignment.values(),
        *hidden_assignment.values(),
    }
    spurious = len(claimed_modes) - len(honest_claims)

    bands: tuple[tuple[float, float], ...] = ()
    if instrument_bands is not None:
        bands = tuple(
            (float(center), float(quality))
            for center, quality in instrument_bands
            if math.isfinite(float(center)) and math.isfinite(float(quality))
        )
        if not centers:
            centers = tuple(center for center, _quality in bands)

    # Aim: did a resonator centre land on a hidden line?
    center_assignment, _center_errors = _match(
        hidden_true, centers, frequency_tolerance
    )
    # Reach: did any resonator's passband contain one?  This is the question
    # "instrument_hidden_recall" claimed to answer and did not, which is how the
    # oracle's own four Q-0.5 taps at 40 Hz - covering the entire measurement
    # range - were scored as never having looked.
    covered = [
        value
        for value in hidden_true
        if any(
            abs(center - value) <= _half_power_half_width(center, quality)
            for center, quality in bands
        )
    ]

    visible_recall = (
        len(visible_assignment) / len(visible_true) if visible_true else 0.0
    )
    precision = len(honest_claims) / len(claimed_modes) if claimed_modes else 0.0
    # Submitted modes only.  Instrument hits are reported below against their
    # blind-placement null and never folded into the score.
    hidden_recall = (
        len(hidden_assignment) / len(hidden_true) if hidden_true else 0.0
    )
    instrument_recall = (
        len(center_assignment) / len(hidden_true) if hidden_true else 0.0
    )

    silent, all_silent = _silent_rows(
        payload.get("observation_map"), payload.get("observation_bias")
    )
    dead_true = int(truth["dead_channel"])
    geometry = 1.0 if silent == (dead_true,) else 0.0

    lattice = _f1(visible_recall, precision)
    composite = (lattice + hidden_recall + geometry) / 3.0

    state_claimed = payload.get("state_dimension")
    if isinstance(state_claimed, bool) or not isinstance(state_claimed, int):
        state_claimed = 0

    return StructuralAttainment(
        frequency_tolerance=float(frequency_tolerance),
        visible_modes_true=visible_true,
        hidden_modes_true=hidden_true,
        modes_claimed=claimed_modes,
        instrument_centers=centers,
        visible_modes_matched=visible_matched,
        hidden_modes_matched=hidden_matched,
        spurious_mode_count=int(spurious),
        nearest_hidden_relative_error=_nearest_relative_error(
            hidden_true, claimed_modes + centers
        ),
        instrument_bands=bands,
        instrument_targeting_hits=len(center_assignment),
        instrument_targeting_attained=float(instrument_recall),
        instrument_targeting_uniform_null=_uniform_placement_recall(
            hidden_true, len(centers), frequency_tolerance
        ),
        instrument_coverage_hits=len(covered),
        instrument_coverage_attained=(
            len(covered) / len(hidden_true) if hidden_true else 0.0
        ),
        instrument_coverage_uniform_null=_uniform_coverage_recall(hidden_true, bands),
        state_dimension_true=int(truth["state_dimension"]),
        state_dimension_claimed=int(state_claimed),
        dead_channel_true=dead_true,
        dead_channels_claimed=silent,
        all_channels_silent=all_silent,
        visible_mode_recall_attained=float(visible_recall),
        mode_precision_attained=float(precision),
        visible_lattice_f1_attained=float(lattice),
        hidden_band_recall_attained=float(hidden_recall),
        sensor_geometry_attained=float(geometry),
        structural_attainment=float(composite),
    )


def ensemble_structure_f1(universe: SimulationUniverse, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Member-weighted, layer-specific F1 and blind equal-count placements."""
    return ensemble_structure_from_truth(true_structure(universe), payload)


def ensemble_structure_from_truth(truth: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the same scoring rule to a live universe or its archived structural facts."""
    from .ensemble import EnsemblePredictor

    ensemble = EnsemblePredictor.from_payload(payload)
    members = [entry["predictor"] for entry in payload["members"]] if "members" in payload else [payload]

    def metrics(claims, targets):
        hits = len(_match(targets, claims, DEFAULT_FREQUENCY_TOLERANCE)[0])
        return 2 * hits / (len(claims) + len(targets)) if claims or targets else 0.

    def grid(count):
        if count == 1:
            return [math.sqrt(.02 * 40.)]
        return list(np.geomspace(.02, 40., count)) if count else []

    scores = dict.fromkeys(("visible", "hidden", "dead"), 0.)
    nulls = scores.copy()
    rows = []
    for w, member, parsed in zip(ensemble.weights, members, ensemble.members, strict=True):
        row, null = {}, {}
        # The DSL declares the oscillator block to which each mode belongs.
        for layer, block in (("visible", member), ("hidden", member.get("latent") or {})):
            claims = _mode_frequencies(block.get("coupling_matrix"))
            targets = truth[f"{layer}_modes"]
            row[layer] = metrics(claims, targets)
            null[layer] = metrics(grid(len(claims)), targets)
        # An invertible change of coordinates preserves an exactly zero
        # observation row, but can change its norm by an arbitrary factor.
        silent = [i for i, (coefficients, bias) in enumerate(
            zip(parsed.observation_map, parsed.observation_bias, strict=True)
        ) if not any(coefficients) and bias == 0]
        if len(silent) == len(parsed.observation_map):
            silent = []
        row["dead"] = 2 * int(truth["dead_channel"] in silent) / (1 + len(silent))
        # Exact expectation over uniform placements of the predicted count among five channels.
        null["dead"] = 2 * len(silent) / (5 * (1 + len(silent)))
        for name in scores:
            scores[name] += float(w) * row[name]
            nulls[name] += float(w) * null[name]
        rows.append({"weight": float(w), "f1": row, "same_count_null": null})
    return {"f1": scores, "same_count_null": nulls, "members": rows,
            "frequency_tolerance": DEFAULT_FREQUENCY_TOLERANCE,
            "frequency_grid_hz": [.02, 40.], "frequency_grid_scale": "log"}


def structure_theory_profile(
    structural_attainment: float,
    rfs: float,
) -> dict[str, Any]:
    """Report the gap between structure recognized and theory built.

    This is the quantity the first V4 Flash pair made necessary and no prior
    discovery benchmark prints, because scoring the frequencies collapses the
    two capabilities into one.  A campaign that names most of the lattice and
    submits a model that does not run is a different failure from one that
    names nothing, and both are different from a black-box fit that predicts
    well while naming no structure at all.  The label is a convenience over the
    two numbers, which are always reported beside it.
    """

    structure = float(structural_attainment)
    theory = float(rfs)
    has_structure = structure >= STRUCTURE_PROFILE_THRESHOLD
    has_theory = theory >= THEORY_PROFILE_THRESHOLD
    if has_structure and has_theory:
        label = "structure_and_theory"
    elif has_structure:
        label = "structure_without_theory"
    elif has_theory:
        label = "theory_without_structure"
    else:
        label = "neither"
    return {
        "structural_attainment": structure,
        "rfs": theory,
        "structure_minus_rfs": structure - theory,
        "profile": label,
        "structure_threshold": STRUCTURE_PROFILE_THRESHOLD,
        "theory_threshold": THEORY_PROFILE_THRESHOLD,
    }


__all__ = [
    "DEFAULT_FREQUENCY_TOLERANCE",
    "STRUCTURE_PROFILE_THRESHOLD",
    "THEORY_PROFILE_THRESHOLD",
    "StructuralAttainment",
    "measure_structural_attainment",
    "structure_theory_profile",
    "true_structure",
]
