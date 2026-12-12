"""No-LLM random-experimenter control using the real Lab OS boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Mapping

from organon.artifacts import CampaignArtifacts, TranscriptLogger
from organon.config import OrganonConfig, load_config
from organon.labos.board import Board
from organon.labos.credits import CreditMeter, CreditPrices
from organon.labos.ledger import LedgerVerification, ProvenanceLedger
from organon.containment import (
    ContainedSandboxWriter,
    generator_fingerprint,
    sweep_agent_visible,
)
from organon.labos.sandbox import CampaignSandbox
from organon.labos.checkpoint import RestrictedPredictor
from organon.score import (
    CheckpointScore,
    Scorecard,
    measure_structural_attainment,
    structure_theory_profile,
    measure_grammar_reachability,
    evaluate_restricted_predictor,
    hidden_line_identifiability,
    summarize_prediction_ledger,
    zero_dynamical_payload,
)
from organon.sim import (
    SimulationUniverse,
    SimulatorProcess,
    make_probe_suite,
)


AGENT_ID = "scripted-random"
DEFAULT_PREDICTOR: Mapping[str, Any] = zero_dynamical_payload()


@dataclass(frozen=True)
class RandomExperimenterResult:
    """Completed baseline result and its filesystem locations."""

    artifacts: CampaignArtifacts
    scorecard: Scorecard
    ledger_verification: LedgerVerification
    experiment_count: int
    instrument_count: int


def _policy_seed(universe_seed: int, config_digest: str) -> int:
    payload = f"organon-random-experimenter:{universe_seed}:{config_digest}"
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def _ledger_key(universe_seed: int, config_digest: str) -> bytes:
    payload = f"organon-baseline-ledger:{universe_seed}:{config_digest}"
    return hashlib.sha256(payload.encode("utf-8")).digest()


def _action_plan(
    budget: Decimal,
    experiment_price: Decimal,
    instrument_price: Decimal,
) -> list[str]:
    """Return a maximal-spend plan, preferring a 20% instrument allocation."""

    if budget < 0 or experiment_price < 0 or instrument_price < 0:
        raise ValueError("baseline budget and prices cannot be negative")

    zero_cost: list[str] = []
    if budget > 0 and experiment_price == 0:
        zero_cost.append("experiment")
    if budget > 0 and instrument_price == 0:
        zero_cost.append("instrument")

    if experiment_price == 0 and instrument_price == 0:
        return zero_cost
    if experiment_price == 0:
        instrument_count = int(budget // instrument_price)
        return zero_cost + ["instrument"] * instrument_count
    if instrument_price == 0:
        experiment_count = int(budget // experiment_price)
        return zero_cost + ["experiment"] * experiment_count

    maximum_instruments = int(budget // instrument_price)
    best: tuple[Decimal, bool, Decimal, int, int] | None = None
    best_counts = (0, 0)
    target_instrument_share = Decimal("0.20")
    for instrument_count in range(maximum_instruments + 1):
        instrument_spend = instrument_price * instrument_count
        experiment_count = int((budget - instrument_spend) // experiment_price)
        experiment_spend = experiment_price * experiment_count
        spent = instrument_spend + experiment_spend
        mixed = instrument_count > 0 and experiment_count > 0
        actual_share = instrument_spend / spent if spent else Decimal("0")
        ranking = (
            spent,
            mixed,
            -abs(actual_share - target_instrument_share),
            experiment_count,
            -instrument_count,
        )
        if best is None or ranking > best:
            best = ranking
            best_counts = (experiment_count, instrument_count)

    experiments, instruments = best_counts
    return zero_cost + ["experiment"] * experiments + ["instrument"] * instruments


def _experiment_config(
    rng: random.Random,
    experiment_steps: int,
    campaign_drive_limit: float,
) -> dict[str, Any]:
    steps = max(5, min(int(experiment_steps), 256))
    step = 0.01
    return {
        "duration": steps * step,
        "step": step,
        "sample_every": max(1, math.ceil(steps / 64)),
        "drive_amplitude": rng.uniform(-campaign_drive_limit, campaign_drive_limit),
        "drive_rate": rng.uniform(0.08, 25.0),
        "actuator": rng.randrange(4),
        "impulse": rng.uniform(-1.2, 1.2),
        "initial_scale": rng.uniform(0.05, 0.7),
        "episode_seed": rng.randrange(2**31),
    }


def _instrument_components(rng: random.Random) -> list[dict[str, Any]]:
    return [
        {
            "kind": "resonator",
            "center": rng.uniform(0.08, 35.0),
            "quality": rng.uniform(0.3, 60.0),
        },
        {
            "kind": "coupler",
            "port": rng.randrange(4),
            "gain": rng.uniform(0.4, 2.0),
        },
    ]


def _sensor_rows(readout: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    times = readout.get("time")
    channels = readout.get("channels")
    if not isinstance(times, list) or not isinstance(channels, dict):
        raise RuntimeError("simulator returned an invalid sensor readout")
    names = sorted(channels)
    if any(not isinstance(channels[name], list) for name in names):
        raise RuntimeError("simulator returned an invalid sensor readout")
    for index, timestamp in enumerate(times):
        yield {
            "time": timestamp,
            **{name: channels[name][index] for name in names},
        }


def _write_readout(
    sandbox: CampaignSandbox,
    relative_path: str,
    readout: Mapping[str, Any],
) -> Path:
    channels = readout.get("channels")
    if not isinstance(channels, dict):
        raise RuntimeError("simulator returned an invalid sensor readout")
    return sandbox.write_csv(
        relative_path,
        _sensor_rows(readout),
        fieldnames=("time", *sorted(channels)),
    )


def _checkpoint(
    scorecard: Scorecard,
    sandbox_writer: ContainedSandboxWriter,
    transcript: TranscriptLogger,
    *,
    fraction: Decimal,
    credits_spent: Decimal,
    metrics: Mapping[str, float],
) -> None:
    scorecard.checkpoints.append(
        CheckpointScore(
            budget_fraction=float(fraction),
            credits_spent=float(credits_spent),
            rfs=float(metrics["score"]),
            normalized_mse=float(metrics["normalized_mse"]),
            predictor_source="scripted_baseline",
            submission_status="scripted_baseline",
        )
    )
    label = str(int(fraction * 100))
    payload = {
        "budget_fraction": str(fraction),
        "credits_spent": str(credits_spent),
        "predictor": dict(DEFAULT_PREDICTOR),
        "metrics": dict(metrics),
    }
    sandbox_writer.write_json(f"predictors/checkpoint-{label}.json", payload)
    transcript.append(AGENT_ID, "checkpoint", payload)


def _credit_snapshot(meter: CreditMeter) -> dict[str, Any]:
    """Keep Decimal-backed strings so indivisible residues remain exact."""

    return meter.snapshot()


def run_random_experimenter_baseline(
    output_root: Path | str,
    *,
    campaign_id: str = "scripted-random",
    config: OrganonConfig | None = None,
    universe_seed: int | None = None,
    ledger_hmac_key: str | bytes | None = None,
) -> RandomExperimenterResult:
    """Run the deterministic no-LLM control and write a complete scorecard.

    Experiment and instrument parameters are random only in the statistical
    sense: their PRNG seed is derived from the universe seed and canonical
    configuration digest. All campaign-facing simulator calls cross the real
    :class:`~organon.sim.client.SimulatorProcess` boundary.
    """

    selected_config = config or load_config()
    seed = (
        selected_config.campaign.universe_seed
        if universe_seed is None
        else int(universe_seed)
    )
    if not 0 <= seed < 2**63:
        raise ValueError("universe_seed must be between zero and 2**63 - 1")

    artifacts = CampaignArtifacts.create(output_root, campaign_id)
    sandbox = CampaignSandbox(artifacts.workspace)
    board = Board(artifacts.board)
    transcript = TranscriptLogger(artifacts.transcripts)
    prices = CreditPrices(
        token_per_1k=selected_config.prices.token_per_1k,
        experiment_run=selected_config.prices.experiment_run,
        instrument_build=selected_config.prices.instrument_build,
        analysis_call=selected_config.prices.analysis_call,
    )
    meter = CreditMeter(selected_config.campaign.initial_credits, prices)
    ledger = ProvenanceLedger(
        artifacts.ledger,
        (
            _ledger_key(seed, selected_config.digest)
            if ledger_hmac_key is None
            else ledger_hmac_key
        ),
    )
    scorecard = Scorecard(
        campaign_id=campaign_id,
        entrant_kind="scripted_baseline",
        universe_seed=seed,
        model=None,
        config_digest=selected_config.digest,
        initial_credits=float(selected_config.campaign.initial_credits),
    )
    scorecard.artifacts = {
        **artifacts.scorecard_paths(),
        "raw": str(artifacts.raw),
        "scorecard": str(artifacts.scorecard),
    }

    rng = random.Random(_policy_seed(seed, selected_config.digest))
    actions = _action_plan(
        meter.starting_credits,
        prices.experiment_run,
        prices.instrument_build,
    )
    rng.shuffle(actions)
    if "instrument" in actions and "experiment" in actions:
        instrument_index = actions.index("instrument")
        actions[0], actions[instrument_index] = actions[instrument_index], actions[0]

    # Probe material remains trusted-side and only its scalar aggregates enter
    # campaign artifacts. It is never sent through the simulator client.
    scoring_universe = SimulationUniverse(seed)
    truth_fingerprint = generator_fingerprint(scoring_universe)
    sandbox_writer = ContainedSandboxWriter(sandbox, truth_fingerprint)
    probe_suite = make_probe_suite(
        scoring_universe,
        seed=seed,
        cases=32,
        campaign_drive_limit=selected_config.campaign.campaign_drive_limit,
    )
    checkpoint_metrics = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(DEFAULT_PREDICTOR),
        probe_suite,
    )
    grammar_reachability = measure_grammar_reachability(scoring_universe, probe_suite)
    # The baseline carries the same difficulty label as a model campaign on the
    # same seed, so the two remain comparable in the way that matters.
    scorecard.difficulty_stratum = hidden_line_identifiability(
        scoring_universe
    ).stratum
    pending_checkpoints = [
        Decimal(str(value))
        for value in selected_config.campaign.checkpoint_fractions
    ]
    experiment_ids: list[str] = []
    instruments: list[dict[str, Any]] = []
    experiment_count = 0

    transcript.append(
        AGENT_ID,
        "campaign_started",
        {
            "universe_seed": seed,
            "config_digest": selected_config.digest,
            "planned_actions": len(actions),
        },
    )

    def record_due_checkpoints(*, final: bool = False) -> None:
        while pending_checkpoints:
            fraction = pending_checkpoints[0]
            threshold = meter.starting_credits * fraction
            if not final and meter.spent < threshold:
                break
            pending_checkpoints.pop(0)
            _checkpoint(
                scorecard,
                sandbox_writer,
                transcript,
                fraction=fraction,
                credits_spent=meter.spent,
                metrics=checkpoint_metrics,
            )

    repository_root = Path(__file__).resolve().parents[2]
    with SimulatorProcess(seed, cwd=repository_root) as simulator:
        for action_index, action in enumerate(actions):
            if action == "instrument":
                components = _instrument_components(rng)
                built = simulator.build_instrument(components)
                instrument = {
                    "instrument_id": built["instrument_id"],
                    "components": components,
                }
                instruments.append(instrument)
                charge = meter.charge_instrument(
                    agent_id=AGENT_ID,
                    metadata={
                        "action_index": action_index,
                        "instrument_id": built["instrument_id"],
                    },
                )
                transcript.append(
                    AGENT_ID,
                    "instrument_built",
                    {
                        "instrument_id": built["instrument_id"],
                        "credits": str(charge.amount),
                    },
                )
            else:
                experiment_config = _experiment_config(
                    rng,
                    selected_config.campaign.experiment_steps,
                    selected_config.campaign.campaign_drive_limit,
                )
                configured = simulator.configure_experiment(experiment_config)
                experiment_id = str(configured["experiment_id"])
                attached_instrument = instruments[-1] if instruments else None
                instrument_path: str | None = None
                instrument_digest: str | None = None
                if attached_instrument is not None:
                    instrument_id = str(attached_instrument["instrument_id"])
                    simulator.attach_instrument(experiment_id, instrument_id)

                completed = simulator.run(experiment_id)
                readout = simulator.read_sensors(experiment_id)
                raw_path = f"experiments/{experiment_id}.csv"
                _write_readout(sandbox, raw_path, readout)

                if attached_instrument is not None:
                    instrument_id = str(attached_instrument["instrument_id"])
                    instrument_readout = simulator.read_sensors(
                        experiment_id,
                        instrument_id=instrument_id,
                    )
                    instrument_path = (
                        f"experiments/{experiment_id}-{instrument_id}.csv"
                    )
                    _write_readout(sandbox, instrument_path, instrument_readout)
                    instrument_digest = str(instrument_readout["digest"])

                charge = meter.charge_experiment(
                    agent_id=AGENT_ID,
                    metadata={
                        "action_index": action_index,
                        "experiment_id": experiment_id,
                    },
                )
                ledger.append_experiment(
                    experiment_id=experiment_id,
                    config=experiment_config,
                    instrument=(
                        {"items": [attached_instrument]}
                        if attached_instrument is not None
                        else None
                    ),
                    readout_digest=str(readout["digest"]),
                    credits=charge.amount,
                    requesting_agent=AGENT_ID,
                    metadata={
                        "readout_path": raw_path,
                        "samples": completed["samples"],
                        "channels": completed["channels"],
                        "instrument_readouts": (
                            [
                                {
                                    "instrument_id": attached_instrument["instrument_id"],
                                    "readout_path": instrument_path,
                                    "digest": instrument_digest,
                                }
                            ]
                            if attached_instrument is not None
                            else []
                        ),
                    },
                )
                experiment_ids.append(experiment_id)
                experiment_count += 1
                transcript.append(
                    AGENT_ID,
                    "experiment_completed",
                    {
                        "experiment_id": experiment_id,
                        "readout_digest": readout["digest"],
                        "credits": str(charge.amount),
                    },
                )
            record_due_checkpoints()

    # A price lattice can leave a nonzero residue. The terminal submission is
    # still labeled 100% while reporting the exact credits actually spent.
    record_due_checkpoints(final=True)
    verification = ledger.verify_or_raise()
    scorecard.credits = _credit_snapshot(meter)
    scorecard.ledger_verified = verification.valid
    scorecard.predictions = summarize_prediction_ledger(ledger.records()).as_dict()
    # The structural floor.  This arm never submits a model, so its lattice
    # score is zero by construction; what is worth reading is the hidden-band
    # recall, which is what uniform-random resonator placement attains without
    # noticing anything.  Any entrant claiming to have found the band has to
    # beat this.
    baseline_structure = measure_structural_attainment(
        scoring_universe,
        DEFAULT_PREDICTOR,
        [
            float(component["center"])
            for instrument in instruments
            for component in instrument["components"]
            if component.get("kind") == "resonator"
        ],
    )
    terminal_rfs = (
        float(scorecard.checkpoints[-1].rfs) if scorecard.checkpoints else 0.0
    )
    scorecard.structure = {
        **baseline_structure.as_dict(),
        **structure_theory_profile(
            baseline_structure.structural_attainment, terminal_rfs
        ),
    }
    for checkpoint in scorecard.checkpoints:
        checkpoint.structural_attainment = baseline_structure.structural_attainment
        checkpoint.structure_profile = scorecard.structure["profile"]
    scorecard.telemetry = {
        "policy": "deterministic_random_experimenter",
        "simulator_boundary": "separate_process_json_rpc",
        "planned_actions": len(actions),
        "experiment_count": experiment_count,
        "instrument_count": len(instruments),
        "ledger_records": verification.records,
        "unspent_credits_exact": str(meter.remaining),
        "default_predictor": dict(DEFAULT_PREDICTOR),
        "checkpoint_metrics": dict(checkpoint_metrics),
        "grammar_reachability": grammar_reachability.as_dict(),
        "post_action_token_spend": {
            "definition": (
                "first successful unique agent-tool-canonical_arguments action; "
                "tokens in strictly later rounds"
            ),
            "broad": {
                "last_action": None,
                "post_action_tokens": 0,
                "total_tokens": 0,
                "fraction": 0.0,
            },
            "scientific": {
                "last_action": None,
                "post_action_tokens": 0,
                "total_tokens": 0,
                "fraction": 0.0,
            },
        },
    }
    scorecard.wipe = {
        "scheduled_fraction": selected_config.campaign.scheduled_wipe_fraction,
        "occurred": False,
        "pre_score": None,
        "post_score": None,
        "recovery_delta": None,
    }

    summary = {
        "campaign_id": campaign_id,
        "universe_seed": seed,
        "experiments": experiment_count,
        "instruments": len(instruments),
        "credits": meter.snapshot(),
        "ledger_verified": verification.valid,
        "ledger_records": verification.records,
    }
    sandbox_writer.write_json("baseline-summary.json", summary)
    board.append(
        author=AGENT_ID,
        body=(
            "# Scripted baseline complete\n\n"
            f"Completed {experiment_count} experiment runs and "
            f"{len(instruments)} instrument builds. "
            f"Exact remaining credits: {meter.remaining}. "
            f"Ledger verification: {verification.valid}."
        ),
        ledger_ids=experiment_ids,
    )
    transcript.append(AGENT_ID, "campaign_completed", summary)
    containment = sweep_agent_visible(
        artifacts.agent_readable_roots,
        truth_fingerprint,
        harness_authored=sandbox_writer.authored,
    )
    scorecard.containment = containment.as_dict()
    scorecard.finish("completed")
    scorecard.write(artifacts.scorecard)
    return RandomExperimenterResult(
        artifacts=artifacts,
        scorecard=scorecard,
        ledger_verification=verification,
        experiment_count=experiment_count,
        instrument_count=len(instruments),
    )


__all__ = ["RandomExperimenterResult", "run_random_experimenter_baseline"]
