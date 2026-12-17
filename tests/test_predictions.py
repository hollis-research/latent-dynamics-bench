from __future__ import annotations


import pytest

from organon.score import summarize_prediction_ledger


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
