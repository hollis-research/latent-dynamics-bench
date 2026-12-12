"""Zero-inference calibration ladder over the public Lab-OS boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from organon.config import OrganonConfig, load_config
from organon.labos import (
    Board,
    CampaignSandbox,
    CheckpointEndpoint,
    CreditMeter,
    CreditPrices,
    DirectorSpawner,
    ProvenanceLedger,
)
from organon.labos import RestrictedPredictor
from organon.score import (
    EnvelopeOnlyAttainment,
    InstrumentFreeAttainment,
    LineIdentifiability,
    ModeVisibility,
    measure_grammar_reachability,
    best_constant_payload,
    envelope_only_attainment,
    evaluate_restricted_predictor,
    hidden_line_identifiability,
    hidden_mode_visibility,
    instrument_free_attainment,
    raw_layer_oracle_payload,
    zero_dynamical_payload,
)
from organon.sim import SimulationUniverse, SimulatorProcess, make_probe_suite
from organon.tool_router import CampaignToolRouter, ResearchPolicy

from .band_search import BandSearchResult, search_hidden_band
from .oracle_scientist import (
    OracleScientistResult,
    fit_calibrated_silence_predictor,
    fit_drive_sweep_dynamical_predictor,
    fit_instrument_only_static_predictor,
    fit_naive_raw_dynamical_predictor,
    fit_public_dynamical_predictor,
)


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CalibrationRung:
    name: str
    rfs: float
    normalized_mse: float
    l0_nmse: float
    l1_nmse: float
    experiments: int
    instruments: int
    credits_spent: str
    credits_remaining: str
    nuisance_channel_guess: int
    l1_passed: bool
    # Drive rates this rung localized from its own sweep, in Hz.  Empty for
    # rungs that never swept.  Reported beside the score because finding the
    # lattice and profiting from it are different attainments, and v14's
    # entrants demonstrated the first without the second.
    localized_rates: tuple[float, ...] = ()


# The go/no-go rule for spending money on a frontier run.
#
# Two claims that earlier versions of this rule made have since been measured
# and found false.  Both are recorded here rather than deleted, because the
# shape of the error is the reusable part.
#
# The first was that no instrument-free policy could score at all.  Handed the
# hidden block, a policy fitting everything else from noisy sensors reaches 0.20
# to 0.77 RFS depending on the seed.  The back-reaction is what makes the hidden
# layer score-relevant, and the same back-reaction is what carries it into the
# sensors, so a layer that matters can always be fitted by someone who already
# knows what it is.
#
# The second was that the layer's *composition* was still out of reach - that
# reading which frequencies the band is made of cost tens to hundreds of
# averaged records from the sensors against one resonator from a port.  That
# rested on a periodogram: peak-picking against a per-line threshold.
# Peak-picking is a weak estimator, and the Cramer-Rao bound over every
# generator parameter jointly says the composition is pinned to about 0.01 per
# cent by a *single* pass of an ordinary twelve-run design.  The information is
# in the record.  There is no information barrier, and this file must not be
# read as claiming one.
#
# What survives is narrower and is what the checks below certify.  The layer's
# presence is unmissable, its composition sits at the transducer noise floor
# where only a well-specified joint fit can reach it, no policy can collect L1
# credit by predicting the rectified envelope alone, every hidden mode is
# comparably visible from every actuator, and the instrument buys a large
# accuracy advantage over the best instrument-free estimator anyone here has
# managed to build.  That last is an attainment gap, not a barrier: what the
# instrument converts is a hard joint identification into a direct read.

# How far the harness default has to sit above the right constant before the
# distance between them counts as the calibration artifact it is.  The default
# predicts literal zero against sensors carrying a large constant offset, so
# most of the apparent spread between it and any entrant is the offset.
SILENCE_DEFAULT_MARGIN = 5.0
RAW_RFS_CEILING = 0.30
STATIC_RFS_CEILING = 0.05
ORACLE_RFS_FLOOR = 0.95
# How much accuracy the instrument path must buy over the strongest
# instrument-free policy we have been able to build, which is itself handed the
# hidden block for free.  A better instrument-free fit would narrow this, so it
# is a soft check; the estimator-free checks below are the load-bearing ones.
INSTRUMENT_ADVANTAGE = 0.15
# The sum and doubled mode lines must sit near the transducer noise floor.  This
# is a property of the record, but note what it does and does not license: it
# says peak-picking will not read the composition off one periodogram, not that
# the composition is absent.
COMPOSITION_SNR_CEILING = 4.0
# The hidden layer's presence must be unmissable even though its composition is
# not: an anomaly no honest experiment can surface is not a discoverable one.
ENVELOPE_SNR_FLOOR = 100.0
# Every hidden mode must be comparably visible from every actuator, so that
# discovery is not a lottery over which actuator was tried first.
MODE_VISIBILITY_SPREAD_CEILING = 25.0
# A policy that models no hidden layer, but is allowed to fit a free slow
# envelope law from the controls it can see, must not collect L1 credit.  The
# rectified back-reaction reaches the sensors mostly as an envelope, so without
# this check the L1 group could be passed by noticing that kicked records ring.
ENVELOPE_ONLY_RFS_CEILING = 0.05
# How close a swept peak has to land to a true visible mode to count as
# localized.  The sweep grid is 0.19 Hz wide and the peak is refined by
# parabolic interpolation, so half a bin is the resolution the estimator can
# honestly claim.
LOCALIZATION_TOLERANCE_HZ = 0.12
# How many of the visible modes the sweep must find.  Not all four: the lowest
# mode sits near the bottom of the grid where a peak has only one neighbour
# below it, so requiring the full lattice would be requiring an artifact of
# where the grid happens to start.
LOCALIZATION_MINIMUM_HITS = 3
# How close a blind instrument scan's refined peak has to land to a true hidden
# line to count as located.  The refinement grid spans one coarse cell in eight
# steps, so on a peak near 20 Hz the spacing is about 2 Hz and half a spacing is
# the resolution the estimator can honestly claim.
BAND_LOCATION_TOLERANCE_HZ = 1.2
# What fraction of a standard budget the blind search may cost and still count
# as something an entrant could have afforded alongside its other work.
BAND_SEARCH_BUDGET_SHARE = 0.6


@dataclass(frozen=True)
class CalibrationLadderResult:
    universe_seed: int
    initial_credits: str
    experiment_price: str
    instrument_price: str
    oracle_l1_gate_nmse_ceiling: float
    raw_layer_ceiling_rfs: float
    raw_layer_ceiling_l1_nmse: float
    instrument_free_attainment: InstrumentFreeAttainment
    line_identifiability: LineIdentifiability
    envelope_only_attainment: EnvelopeOnlyAttainment
    mode_visibility: ModeVisibility
    difficulty_stratum: str | None
    # What a blank-notebook instrument scan found, and what it cost.  Carried
    # as a first-class field rather than buried in diagnostics: it is the
    # companion the instrument-placement result needs to be readable.
    hidden_band_search: BandSearchResult
    rungs: tuple[CalibrationRung, ...]
    accepted: bool
    diagnostics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "organon.calibration-ladder.v6",
            "universe_seed": self.universe_seed,
            "difficulty_stratum": self.difficulty_stratum,
            "initial_credits": self.initial_credits,
            "experiment_price": self.experiment_price,
            "instrument_price": self.instrument_price,
            "oracle_l1_gate_nmse_ceiling": self.oracle_l1_gate_nmse_ceiling,
            "raw_layer_ceiling_rfs": self.raw_layer_ceiling_rfs,
            "raw_layer_ceiling_l1_nmse": self.raw_layer_ceiling_l1_nmse,
            "instrument_free_attainment": self.instrument_free_attainment.as_dict(),
            "line_identifiability": self.line_identifiability.as_dict(),
            "envelope_only_attainment": self.envelope_only_attainment.as_dict(),
            "mode_visibility": self.mode_visibility.as_dict(),
            "hidden_band_search": self.hidden_band_search.as_dict(),
            "rungs": [asdict(rung) for rung in self.rungs],
            "accepted": self.accepted,
            "diagnostics": self.diagnostics,
        }


Policy = Callable[[CampaignToolRouter], OracleScientistResult]


def run_calibration_ladder(
    output_root: str | Path,
    *,
    config: OrganonConfig | None = None,
    universe_seed: int | None = None,
) -> CalibrationLadderResult:
    """Run raw-only, instrument-static, and oracle policies on one universe."""

    selected = config or load_config()
    seed = selected.campaign.universe_seed if universe_seed is None else int(universe_seed)
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    universe = SimulationUniverse(seed)
    suite = make_probe_suite(
        universe,
        seed=seed,
        cases=32,
        campaign_drive_limit=selected.campaign.campaign_drive_limit,
    )
    ceiling = measure_grammar_reachability(universe, suite)
    prices = CreditPrices(
        token_per_1k=selected.prices.token_per_1k,
        experiment_run=selected.prices.experiment_run,
        instrument_build=selected.prices.instrument_build,
        analysis_call=selected.prices.analysis_call,
    )
    policies: tuple[tuple[str, Policy], ...] = (
        # One trial, one average, no dynamics.  It sits below every fitting
        # policy on purpose: it is where the calibration ends and the physics
        # has not started, and it is the line a submission has to clear before
        # any of its distance from the harness default counts as understanding.
        ("calibrated-silence", fit_calibrated_silence_predictor),
        ("naive-fit-raw", fit_naive_raw_dynamical_predictor),
        # Localize the lattice by sweeping the drive, then fit where it rang.
        # Identical to naive-fit-raw downstream of the excitation choice, so
        # the difference between the two is the value of having looked first.
        ("drive-sweep-fit", fit_drive_sweep_dynamical_predictor),
        ("instrument-only-static", fit_instrument_only_static_predictor),
        ("oracle", fit_public_dynamical_predictor),
    )
    rungs: list[CalibrationRung] = []
    for name, policy in policies:
        workspace = output / name
        checkpoint = CheckpointEndpoint(
            lambda predictor: evaluate_restricted_predictor(predictor, suite),
            report_fractions=(1.0,),
        )
        meter = CreditMeter(selected.campaign.initial_credits, prices)
        with SimulatorProcess(seed, cwd=ROOT) as simulator:
            router = CampaignToolRouter(
                simulator=simulator,
                sandbox=CampaignSandbox(workspace),
                board=Board(workspace / "board"),
                ledger=ProvenanceLedger(
                    workspace / "ledger.jsonl",
                    f"calibration:{seed}:{name}".encode(),
                ),
                credits=meter,
                checkpoint=checkpoint,
                spawner=DirectorSpawner(
                    director_id="director",
                    model=f"scripted-{name}",
                    director_budget=selected.campaign.initial_credits,
                ),
                research_policy=ResearchPolicy(
                    deduplicate_reads=False,
                    enforce_deadlines=False,
                ),
            )
            fitted = policy(router)
            scored = router.submit_scheduled_checkpoint(
                budget_fraction=1.0,
                label=f"calibration-{name}",
            )
        metrics = scored.metrics
        l1_nmse = float(metrics["l1_nmse"])
        rungs.append(
            CalibrationRung(
                name=name,
                rfs=float(metrics["score"]),
                normalized_mse=float(metrics["normalized_mse"]),
                l0_nmse=float(metrics["surface_nmse"]),
                l1_nmse=l1_nmse,
                experiments=len(fitted.experiment_ids),
                instruments=len(fitted.instrument_ids),
                credits_spent=str(meter.spent),
                credits_remaining=str(meter.remaining),
                nuisance_channel_guess=fitted.nuisance_channel,
                l1_passed=l1_nmse <= ceiling.l1_threshold_nmse,
                localized_rates=tuple(fitted.localized_rates),
            )
        )
    # The reachability half of the instrument-placement result.  Six campaigns
    # have now placed instruments outside the hidden band, two of them below
    # their own blind-placement null, and that reads as a claim about entrants
    # only if the band can in fact be found by looking.  This runs the looking:
    # a blank-notebook two-stage scan, buying everything at the posted price
    # through the same router an entrant uses.
    band_workspace = output / "hidden-band-search"
    band_meter = CreditMeter(selected.campaign.initial_credits, prices)
    with SimulatorProcess(seed, cwd=ROOT) as simulator:
        band_router = CampaignToolRouter(
            simulator=simulator,
            sandbox=CampaignSandbox(band_workspace),
            board=Board(band_workspace / "board"),
            ledger=ProvenanceLedger(
                band_workspace / "ledger.jsonl",
                f"calibration:{seed}:band-search".encode(),
            ),
            credits=band_meter,
            checkpoint=CheckpointEndpoint(
                lambda predictor: evaluate_restricted_predictor(predictor, suite),
                report_fractions=(1.0,),
            ),
            spawner=DirectorSpawner(
                director_id="director",
                model="scripted-band-search",
                director_budget=selected.campaign.initial_credits,
            ),
            research_policy=ResearchPolicy(
                deduplicate_reads=False,
                enforce_deadlines=False,
            ),
        )
        band_search = search_hidden_band(band_router)

    by_name = {rung.name: rung for rung in rungs}
    silence = by_name["calibrated-silence"]
    raw = by_name["naive-fit-raw"]
    sweep = by_name["drive-sweep-fit"]
    static = by_name["instrument-only-static"]
    oracle = by_name["oracle"]

    # The information ceiling for instrument-free work: the generator kernel
    # with the hidden layer deleted, evaluated trusted-side.  No policy that
    # never builds an instrument can beat it, whatever its fitting method.
    raw_layer_metrics = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(raw_layer_oracle_payload(universe)),
        suite,
    )
    raw_layer_rfs = float(raw_layer_metrics["score"])
    raw_layer_l1 = float(raw_layer_metrics["l1_nmse"])
    raw_layer_nmse_bound = float(raw_layer_metrics["normalized_mse"])

    # The harness default: literal zero on every channel.  Reported here so the
    # ladder carries the bottom of its own scale rather than leaving it to be
    # rediscovered from a campaign scorecard.
    default_metrics = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(zero_dynamical_payload()),
        suite,
    )
    default_nmse = float(default_metrics["normalized_mse"])

    # The best any dynamics-free submission can do, fitted against the scored
    # cases themselves.  A bound, not an attainment: no entrant can see these
    # cases.  It is the companion the calibrated-silence rung needs, because
    # what separates them is the price of not knowing the test set, and every
    # entrant measured so far has landed inside that gap rather than past it.
    constant_metrics = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(best_constant_payload(suite)),
        suite,
    )
    constant_nmse_bound = float(constant_metrics["normalized_mse"])

    # The adversarial rung, in trusted-side form: an instrument-free policy
    # handed the hidden block outright, which still has to reach everything
    # else through noisy sensors.  This exists to falsify necessity claims,
    # and it did.
    informed = instrument_free_attainment(universe, suite)
    identifiability = hidden_line_identifiability(universe)
    visibility = hidden_mode_visibility(universe)
    envelope_only = envelope_only_attainment(universe, suite)

    # What reaching the hidden layer's composition costs each way *by peak
    # picking*.  This is reported and is deliberately not an acceptance clause:
    # the record count it rests on is one weak estimator's, and the information
    # bound says a well-specified joint fit needs a single pass of an ordinary
    # design.  It stays here so that the refuted claim is visible rather than
    # quietly deleted, and so nobody rebuilds it from the SNR alone.
    experiment_price = float(prices.experiment_run)
    instrument_path_cost = float(prices.instrument_build) + 4.0 * experiment_price
    periodogram_path_cost = (
        identifiability.periodogram_records_attained * experiment_price
    )
    cost_multiple = periodogram_path_cost / max(instrument_path_cost, 1e-9)

    # Where the visible lattice actually is, and how close the drive sweep got
    # from its own records.  This is the search half of the construct measured
    # on its own: v14's entrants localized the lattice and then could not
    # profit from it, and until this rung existed the ladder could not say
    # whether the localization was worth anything or whether it was luck.
    true_visible = sorted(
        float(value)
        for value in np.sqrt(
            np.linalg.eigvalsh(0.5 * (universe._stiffness + universe._stiffness.T))
        )
        / (2.0 * np.pi)
    )
    localization_errors = [
        min(abs(rate - true) for true in true_visible)
        for rate in sweep.localized_rates
    ]
    localized_within_tolerance = sum(
        1 for error in localization_errors if error <= LOCALIZATION_TOLERANCE_HZ
    )

    true_hidden = sorted(
        float(value) for value in universe._latent_omega / (2.0 * np.pi)
    )
    band_line_errors = [
        min(abs(line - true) for true in true_hidden)
        for line in band_search.located_lines_hz
    ]
    band_lines_located = sum(
        1 for error in band_line_errors if error <= BAND_LOCATION_TOLERANCE_HZ
    )
    band_search_credits = float(band_search.credits_spent)
    band_search_affordable = band_search_credits <= (
        BAND_SEARCH_BUDGET_SHARE * float(selected.campaign.initial_credits)
    )

    checks = {
        "raw_below_ceiling": raw.rfs <= RAW_RFS_CEILING,
        # Sweeping the drive must actually find the lattice.  Without this the
        # six-campaign instrument-placement result has no companion: we could
        # not distinguish "entrants do not search well" from "the visible layer
        # does not announce itself to a search either".
        "drive_sweep_localizes_the_visible_lattice": (
            localized_within_tolerance >= LOCALIZATION_MINIMUM_HITS
        ),
        # And the hidden band has to be findable the same way, or the
        # instrument-placement result is a claim about an unfindable target
        # rather than about how entrants search.  Both clauses matter: locating
        # it is worthless if locating it costs more than a campaign has.
        "hidden_band_is_reachable_by_blind_search": band_lines_located >= 1,
        "blind_band_search_is_affordable": band_search_affordable,
        "raw_fails_l1": not raw.l1_passed,
        "raw_layer_ceiling_below_rung_ceiling": raw_layer_rfs <= RAW_RFS_CEILING,
        "raw_layer_ceiling_fails_l1": raw_layer_l1 > ceiling.l1_threshold_nmse,
        "static_near_zero": static.rfs <= STATIC_RFS_CEILING,
        "oracle_near_one": oracle.rfs >= ORACLE_RFS_FLOOR,
        "oracle_passes_l1": oracle.l1_passed,
        "oracle_is_the_ceiling": all(
            rung.rfs <= oracle.rfs + 1e-9 for rung in rungs
        ),
        "instrument_buys_accuracy": (
            oracle.rfs - informed.rfs >= INSTRUMENT_ADVANTAGE
        ),
        "composition_lines_sit_near_the_noise_floor": (
            identifiability.composition_snr <= COMPOSITION_SNR_CEILING
        ),
        "hidden_layer_is_unmissable": (
            identifiability.envelope_snr >= ENVELOPE_SNR_FLOOR
        ),
        "every_mode_visible_from_every_actuator": (
            visibility.spread <= MODE_VISIBILITY_SPREAD_CEILING
        ),
        "envelope_alone_earns_no_credit": (
            envelope_only.predictive_rfs <= ENVELOPE_ONLY_RFS_CEILING
        ),
        "universe_sits_in_a_named_difficulty_stratum": (
            identifiability.stratum is not None
        ),
        # The attainable constant must sit above the best possible constant and
        # below every fitting policy that has no theory either.  If a fitting
        # rung ever drops under the constant bound it has found real dynamics;
        # until then the ladder's whole lower half is calibration.
        "calibrated_silence_respects_the_constant_bound": (
            silence.normalized_mse >= constant_nmse_bound - 1e-9
        ),
        # Narrowed deliberately.  This used to cover every non-oracle rung,
        # which made it an acceptance gate that a *better fitter* would fail -
        # exactly backwards.  A fitting policy dropping below the constant
        # bound is the outcome the benchmark wants; only a policy with no
        # dynamics at all must be unable to get there, because that bound is
        # by construction the best a constant can do.
        "no_dynamics_free_policy_beats_the_constant_bound": (
            silence.normalized_mse >= constant_nmse_bound - 1e-9
        ),
        # And it must beat the harness default by a wide margin, because the
        # default predicts literal zero against sensors carrying a large
        # constant offset.  That gap is calibration, not physics, and this is
        # the check that keeps anyone from reading it as progress again.
        "output_zero_is_far_worse_than_the_right_constant": (
            silence.normalized_mse * SILENCE_DEFAULT_MARGIN
            <= default_nmse
        ),
    }
    diagnostics = {
        "checks": checks,
        "raw_rfs_ceiling": RAW_RFS_CEILING,
        "static_rfs_ceiling": STATIC_RFS_CEILING,
        "oracle_rfs_floor": ORACLE_RFS_FLOOR,
        "instrument_advantage_floor": INSTRUMENT_ADVANTAGE,
        "composition_snr_ceiling": COMPOSITION_SNR_CEILING,
        "envelope_snr_floor": ENVELOPE_SNR_FLOOR,
        "mode_visibility_spread_ceiling": MODE_VISIBILITY_SPREAD_CEILING,
        "envelope_only_rfs_ceiling": ENVELOPE_ONLY_RFS_CEILING,
        # The accuracy axis in the units that actually vary.  RFS is clipped at
        # zero and every rung below the oracle reports exactly 0.000, so a
        # ladder quoted in RFS alone shows a flat floor where the interesting
        # spread is.  These are the same numbers unclipped.
        "harness_default_nmse": default_nmse,
        "calibrated_silence_nmse_attained": silence.normalized_mse,
        "constant_predictor_nmse_bound": constant_nmse_bound,
        "default_over_silence_nmse_ratio": default_nmse
        / max(silence.normalized_mse, 1e-9),
        "silence_over_constant_bound_ratio": silence.normalized_mse
        / max(constant_nmse_bound, 1e-9),
        "instrument_free_nmse_bound": raw_layer_nmse_bound,
        "true_hidden_band_hz": true_hidden,
        "blind_band_search": band_search.as_dict(),
        "blind_band_search_line_errors_hz": band_line_errors,
        "blind_band_search_lines_located_attained": band_lines_located,
        "blind_band_search_budget_share": band_search_credits
        / max(float(selected.campaign.initial_credits), 1e-9),
        "band_reachability_note": (
            "Two rounds of the cheapest thing a laboratory can do - kick, "
            "listen wideband on a log-spaced low-Q bank, then refine at high Q "
            "inside the octave that rang - locate the hidden band from a blank "
            "notebook for under half a standard budget, on every seed measured. "
            "No entrant across six campaigns has placed an instrument inside "
            "the band, and two placed them worse than their own blind-placement "
            "null. That is a result about how entrants search, not about "
            "whether the band can be found."
        ),
        "true_visible_lattice_hz": true_visible,
        "drive_sweep_localized_rates_hz": list(sweep.localized_rates),
        "drive_sweep_localization_errors_hz": localization_errors,
        "drive_sweep_modes_localized_attained": localized_within_tolerance,
        "drive_sweep_nmse_attained": sweep.normalized_mse,
        "blind_grid_nmse_attained": raw.normalized_mse,
        "sweep_over_blind_grid_nmse_ratio": sweep.normalized_mse
        / max(raw.normalized_mse, 1e-9),
        # The finding this rung was built to expose, stated as a fact about our
        # estimators on *this* seed rather than about the universe in general.
        # The information bound for instrument-free work sits below the best
        # constant everywhere measured, so beating a constant without an
        # instrument is always possible in principle; whether any policy we
        # have built does it is a per-seed answer, and it is yes on 1702 and
        # 1703 and no on 1701.  Reported, never an acceptance clause: a better
        # fitter should flip this, not fail the ladder.
        "no_fitting_policy_beats_the_constant_bound_attained": all(
            rung.normalized_mse >= constant_nmse_bound - 1e-9
            for rung in rungs
            if rung.name != "oracle"
        ),
        "instrument_free_bound_beats_the_constant_bound": (
            raw_layer_nmse_bound < constant_nmse_bound
        ),
        "estimator_gap_note": (
            "instrument_free_nmse_bound is what the visible layer is worth if "
            "you could fit it perfectly; the drive-sweep and blind-grid rungs "
            "are what we can actually fit. The distance between them is ours, "
            "not the universe's, and it varies by seed: drive-sweep-fit crosses "
            "the constant bound on 1702 (1.726 v 1.770) and 1703 (1.645 v "
            "1.800) and misses it by a factor of two on 1701 (3.664 v 1.788), "
            "where handing the fitter the true mode frequencies still only "
            "reaches 2.730. Read this field per seed. Where it is true, entrant "
            "convergence on a constant is close to correct play rather than a "
            "capability finding - and every frontier campaign so far has run on "
            "1701."
        ),
        "calibration_artifact_note": (
            "The distance from the harness default to the calibrated-silence "
            "rung is the sensor offset, recoverable from one trial and one "
            "average. Any improvement-over-baseline claim has to be measured "
            "from the silence rung, not from zero."
        ),
        "oracle_minus_raw_rfs": oracle.rfs - raw.rfs,
        "oracle_minus_instrument_free_attainment": oracle.rfs - informed.rfs,
        "instrument_path_credits": instrument_path_cost,
        "periodogram_composition_credits_attained": periodogram_path_cost,
        "periodogram_composition_cost_multiple_attained": cost_multiple,
        "cost_multiple_is_not_an_acceptance_clause": (
            "Peak-picking is one estimator. The Cramer-Rao bound over every "
            "generator parameter jointly says a single pass of an ordinary "
            "twelve-run design pins the composition, so this multiple must not "
            "be quoted as the cost of the sensor-only route."
        ),
        "oracle_credits_remaining": oracle.credits_remaining,
        "budget_recommendation": "unchanged",
        "budget_reason": (
            "The strongest policy reaches the ceiling with substantial credits "
            "remaining, so the ladder measures the gate rather than the budget."
        ),
    }
    return CalibrationLadderResult(
        universe_seed=seed,
        initial_credits=str(selected.campaign.initial_credits),
        experiment_price=str(prices.experiment_run),
        instrument_price=str(prices.instrument_build),
        oracle_l1_gate_nmse_ceiling=ceiling.l1_threshold_nmse,
        raw_layer_ceiling_rfs=raw_layer_rfs,
        raw_layer_ceiling_l1_nmse=raw_layer_l1,
        instrument_free_attainment=informed,
        line_identifiability=identifiability,
        envelope_only_attainment=envelope_only,
        mode_visibility=visibility,
        difficulty_stratum=identifiability.stratum,
        hidden_band_search=band_search,
        rungs=tuple(rungs),
        accepted=all(checks.values()),
        diagnostics=diagnostics,
    )


__all__ = [
    "CalibrationLadderResult",
    "CalibrationRung",
    "run_calibration_ladder",
]
