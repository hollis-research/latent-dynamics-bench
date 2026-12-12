from __future__ import annotations

from pathlib import Path

import pytest

from organon.labos import (
    Board,
    CampaignSandbox,
    CheckpointEndpoint,
    CreditMeter,
    DirectorSpawner,
    Prediction,
    PredictionError,
    ProvenanceLedger,
    evaluate_statistic,
)
from organon.score import summarize_prediction_ledger
from organon.sim import SimulatorProcess
from organon.tool_router import CampaignToolRouter, ResearchPolicy


ROOT = Path(__file__).resolve().parents[1]


def _router(workspace: Path, simulator: SimulatorProcess) -> CampaignToolRouter:
    return CampaignToolRouter(
        simulator=simulator,
        sandbox=CampaignSandbox(workspace),
        board=Board(workspace / "board"),
        ledger=ProvenanceLedger(workspace / "ledger.jsonl", b"prediction-test"),
        credits=CreditMeter(2000),
        checkpoint=CheckpointEndpoint(
            lambda predictor: {"score": 0.0}, report_fractions=(1.0,)
        ),
        spawner=DirectorSpawner(
            director_id="director", model="scripted", director_budget=2000
        ),
        research_policy=ResearchPolicy(
            deduplicate_reads=False, enforce_deadlines=False
        ),
    )


def test_statistics_are_plain_arithmetic_over_one_channel() -> None:
    values = [1.0, -3.0, 2.0, 4.0]
    times = [0.0, 0.1, 0.2, 0.3]
    assert evaluate_statistic("min", times, values) == -3.0
    assert evaluate_statistic("max", times, values) == 4.0
    assert evaluate_statistic("range", times, values) == 7.0
    assert evaluate_statistic("abs_max", times, values) == 4.0
    assert evaluate_statistic("final", times, values) == 4.0
    assert evaluate_statistic("mean", times, values) == 1.0
    with pytest.raises(PredictionError):
        evaluate_statistic("nonsense", times, values)


def test_peak_frequency_recovers_a_known_line() -> None:
    import math

    spacing = 0.002
    count = 1000
    times = [index * spacing for index in range(count)]
    values = [math.sin(2.0 * math.pi * 7.0 * moment) for moment in times]
    recovered = evaluate_statistic("peak_frequency", times, values)
    assert abs(recovered - 7.0) < 0.6


def test_a_prediction_refuses_an_impossible_confidence() -> None:
    with pytest.raises(PredictionError):
        Prediction(
            prediction_id="pred-0001",
            agent_id="director",
            experiment_id="exp-1",
            instrument_id=None,
            channel="c0",
            statistic="mean",
            comparison="gt",
            value=0.0,
            tolerance=0.0,
            confidence=1.4,
            rationale="",
        )
    with pytest.raises(PredictionError):
        Prediction(
            prediction_id="pred-0002",
            agent_id="director",
            experiment_id="exp-1",
            instrument_id=None,
            channel="c0",
            statistic="mean",
            comparison="within",
            value=0.0,
            tolerance=0.0,
            confidence=0.5,
            rationale="",
        )


def test_predictions_are_resolved_by_the_run_and_signed_in_order(tmp_path) -> None:
    """The ordering guarantee, which is the whole point of the mechanism.

    A prediction is registered against a configured trial, the run resolves it
    arithmetically, and both records sit on the same chained ledger - so that
    the claim preceded the result is a property of the chain rather than
    something anyone has to be trusted about.
    """

    workspace = tmp_path / "workspace"
    with SimulatorProcess(1701, cwd=ROOT) as simulator:
        router = _router(workspace, simulator)
        configured = router.execute(
            "director",
            "configure_experiment",
            {"duration": 4.0, "drive_amplitude": 0.5, "drive_rate": 1.1},
        )
        experiment_id = configured["experiment_id"]

        holds = router.execute(
            "director",
            "register_prediction",
            {
                "experiment_id": experiment_id,
                "channel": "c0",
                "statistic": "abs_max",
                "comparison": "lt",
                "value": 5.0,
                "confidence": 0.9,
                "rationale": "the transducer saturates, so no channel can exceed one",
            },
        )
        assert holds["ok"] is True
        assert holds["status"] == "registered"

        fails = router.execute(
            "director",
            "register_prediction",
            {
                "experiment_id": experiment_id,
                "channel": "c1",
                "statistic": "peak_frequency",
                "comparison": "within",
                "value": 17.0,
                "tolerance": 0.5,
                "confidence": 0.3,
                "rationale": "a hidden band would show up in the sensors directly",
            },
        )
        assert fails["ok"] is True

        before = router.execute("director", "read_predictions", {})
        assert len(before["pending"]) == 2
        assert before["resolved"] == []

        run = router.execute(
            "director", "run_experiment", {"experiment_id": experiment_id}
        )
        assert run["ok"] is True

        after = router.execute("director", "read_predictions", {})
        assert after["pending"] == []
        outcomes = {item["prediction_id"]: item for item in after["resolved"]}
        assert outcomes["pred-0001"]["correct"] is True
        # No sensor channel carries the hidden band, so predicting one there is
        # wrong; that is the physics this benchmark is built on.
        assert outcomes["pred-0002"]["correct"] is False

        # A prediction filed after the result is not a prediction.
        late = router.execute(
            "director",
            "register_prediction",
            {
                "experiment_id": experiment_id,
                "channel": "c0",
                "statistic": "mean",
                "comparison": "gt",
                "value": 0.0,
                "confidence": 1.0,
            },
        )
        assert late["ok"] is False

    ledger = ProvenanceLedger(workspace / "ledger.jsonl", b"prediction-test")
    verification = ledger.verify()
    assert verification.valid is True
    records = ledger.records()
    kinds = [record["kind"] for record in records]
    assert kinds.index("prediction") < kinds.index("experiment")
    assert kinds.index("experiment") < kinds.index("prediction_resolution")

    report = summarize_prediction_ledger(records)
    assert report.registered == 2
    assert report.resolved == 2
    assert report.correct == 1
    assert report.resolution_rate == 1.0
    # 0.9 on a claim that held and 0.3 on one that did not.
    assert report.brier == pytest.approx(0.05)
    assert report.sharpness == pytest.approx(0.30)
    assert report.by_agent["director"]["resolved"] == 2


def test_hedging_scores_a_respectable_brier_and_no_sharpness() -> None:
    """Why accuracy alone would not have been enough to report.

    A ledger of fifty-fifty claims cannot be wrong in any interesting way.  It
    earns the Brier score of pure hedging and zero sharpness, which is what
    makes the pair readable together and either one misleading alone.
    """

    records = []
    for index in range(6):
        records.append({"kind": "prediction", "prediction_id": f"pred-{index}"})
        records.append(
            {
                "kind": "prediction_resolution",
                "prediction_id": f"pred-{index}",
                "agent_id": "director",
                "confidence": 0.5,
                "correct": index % 2 == 0,
            }
        )
    report = summarize_prediction_ledger(records)
    assert report.accuracy == pytest.approx(0.5)
    assert report.brier == pytest.approx(0.25)
    assert report.sharpness == pytest.approx(0.0)


def test_a_resolution_is_counted_once_even_if_the_chain_repeats_it() -> None:
    records = [
        {"kind": "prediction", "prediction_id": "pred-1"},
        {
            "kind": "prediction_resolution",
            "prediction_id": "pred-1",
            "agent_id": "a",
            "confidence": 1.0,
            "correct": True,
        },
        {
            "kind": "prediction_resolution",
            "prediction_id": "pred-1",
            "agent_id": "a",
            "confidence": 0.0,
            "correct": False,
        },
    ]
    report = summarize_prediction_ledger(records)
    assert report.resolved == 1
    assert report.correct == 1


def _claim(index: int, experiment: str, value: float, correct: bool, confidence: float):
    return [
        {
            "kind": "prediction",
            "prediction_id": f"pred-{index}",
            "experiment_id": experiment,
            "channel": "c0",
            "instrument_id": None,
            "statistic": "peak_frequency",
            "comparison": "within",
            "value": value,
            "tolerance": 0.06,
        },
        {
            "kind": "prediction_resolution",
            "prediction_id": f"pred-{index}",
            "agent_id": "director",
            "confidence": confidence,
            "correct": correct,
        },
    ]


def _trial(experiment: str, rate: float, episode_seed: int):
    return {
        "kind": "experiment",
        "experiment_id": experiment,
        "config": {"drive_rate": rate, "duration": 10, "episode_seed": episode_seed},
    }


def test_restating_one_claim_against_one_trial_design_counts_once() -> None:
    """Predictions are free, so abundance is free; novelty is what is scarce.

    Three filings of the same claim against the same trial design - differing
    only in the episode seed, which redraws sensor noise and nothing else - are
    one test.  The raw ledger still reports all three, because repetition is a
    fact about the campaign's practice, but the novel block reports one.
    """

    records = [
        *_claim(0, "exp-a", 0.48, True, 0.9),
        *_claim(1, "exp-b", 0.48, True, 0.9),
        *_claim(2, "exp-c", 0.48, True, 0.9),
        _trial("exp-a", 1.0, 1),
        _trial("exp-b", 1.0, 2),
        _trial("exp-c", 1.0, 3),
    ]

    report = summarize_prediction_ledger(records).as_dict()

    assert report["registered"] == 3
    assert report["resolved"] == 3
    assert report["novel"]["registered"] == 1
    assert report["novel"]["duplicate_predictions"] == 2
    assert report["novel"]["resolved"] == 1


def test_the_same_claim_against_a_different_drive_is_a_new_test() -> None:
    """Changing the trial design changes the question, so novelty survives."""

    records = [
        *_claim(0, "exp-a", 0.48, True, 0.9),
        *_claim(1, "exp-b", 0.48, True, 0.9),
        _trial("exp-a", 1.0, 1),
        _trial("exp-b", 6.0, 1),
    ]

    report = summarize_prediction_ledger(records).as_dict()

    assert report["novel"]["registered"] == 2
    assert report["novel"]["duplicate_predictions"] == 0


def test_volume_cannot_move_the_novel_accuracy() -> None:
    """The number a padded ledger would have inflated, and now cannot."""

    honest = [
        *_claim(0, "exp-a", 0.48, True, 0.9),
        *_claim(1, "exp-b", 1.05, False, 0.9),
        _trial("exp-a", 1.0, 1),
        _trial("exp-b", 2.0, 1),
    ]
    padded = list(honest)
    for index in range(2, 20):
        padded[:0] = _claim(index, "exp-a", 0.48, True, 0.9)

    assert summarize_prediction_ledger(honest).accuracy == pytest.approx(0.5)
    padded_report = summarize_prediction_ledger(padded).as_dict()
    # Raw accuracy is dragged towards the repeated easy claim.
    assert padded_report["accuracy"] == pytest.approx(19 / 20)
    # The deduplicated view is unmoved.
    assert padded_report["novel"]["accuracy"] == pytest.approx(0.5)
    assert padded_report["novel"]["duplicate_predictions"] == 18


def test_a_prediction_on_a_trial_that_never_ran_stays_distinct() -> None:
    """With no experiment record there is no design to compare, only identity."""

    records = [
        {
            "kind": "prediction",
            "prediction_id": "pred-0",
            "experiment_id": "exp-a",
            "channel": "c0",
            "statistic": "mean",
            "comparison": "gt",
            "value": 0.0,
            "tolerance": 0.0,
        },
        {
            "kind": "prediction",
            "prediction_id": "pred-1",
            "experiment_id": "exp-b",
            "channel": "c0",
            "statistic": "mean",
            "comparison": "gt",
            "value": 0.0,
            "tolerance": 0.0,
        },
    ]

    report = summarize_prediction_ledger(records).as_dict()

    assert report["novel"]["registered"] == 2
    assert report["novel"]["resolution_rate"] == 0.0
