from __future__ import annotations


import pytest

from organon.score import CheckpointScore, Scorecard, aggregate_scorecards, summarize
from organon.score.aggregate import aggregate_ladder_rungs
from organon.seeds import derive_seeds, seed_output_root


def _scorecard(seed: int, *, terminal_rfs: float, spent: float) -> Scorecard:
    card = Scorecard(
        campaign_id=f"model-{seed}",
        entrant_kind="model",
        universe_seed=seed,
        model="chat-a",
        config_digest="digest",
        initial_credits=2000.0,
    )
    card.checkpoints.append(
        CheckpointScore(
            budget_fraction=0.25,
            credits_spent=spent / 2,
            rfs=terminal_rfs / 2,
            normalized_mse=1.0,
        )
    )
    card.checkpoints.append(
        CheckpointScore(
            budget_fraction=1.0,
            credits_spent=spent,
            rfs=terminal_rfs,
            normalized_mse=1.0 - terminal_rfs,
            label="terminal",
            submission_status="agent_submitted",
            baseline_relative_score=terminal_rfs,
        )
    )
    card.credits = {"spent": spent, "remaining": 2000.0 - spent}
    card.ledger_verified = True
    card.finish("completed")
    return card


def test_derive_seeds_is_consecutive_and_bounded() -> None:
    assert derive_seeds(1701, 5) == (1701, 1702, 1703, 1704, 1705)
    assert derive_seeds(1701, 1) == (1701,)
    assert seed_output_root("/tmp/run", 1702).name == "seed-1702"
    with pytest.raises(ValueError):
        derive_seeds(1701, 0)
    with pytest.raises(ValueError):
        derive_seeds(-1, 2)
    with pytest.raises(ValueError):
        derive_seeds(2**63 - 1, 2)


def test_summarize_reports_mean_sample_spread_and_every_value() -> None:
    spread = summarize({1701: 0.2, 1702: 0.4, 1703: 0.6})

    assert spread.count == 3
    assert spread.mean == pytest.approx(0.4)
    assert spread.stdev == pytest.approx(0.2)
    assert (spread.minimum, spread.maximum) == (0.2, 0.6)
    assert spread.spread == pytest.approx(0.4)
    assert spread.by_seed == {1701: 0.2, 1702: 0.4, 1703: 0.6}
    assert spread.as_dict()["by_seed"] == {"1701": 0.2, "1702": 0.4, "1703": 0.6}


def test_single_seed_reports_zero_spread_rather_than_failing() -> None:
    spread = summarize({1701: 0.5})

    assert (spread.count, spread.mean, spread.stdev, spread.spread) == (1, 0.5, 0.0, 0.0)


def test_aggregate_scorecards_summarizes_checkpoints_and_statuses() -> None:
    aggregate = aggregate_scorecards(
        {
            1701: _scorecard(1701, terminal_rfs=0.4, spent=1000.0),
            1702: _scorecard(1702, terminal_rfs=0.8, spent=1400.0),
        },
        label="chat-a",
    )

    assert aggregate.label == "chat-a"
    assert aggregate.seeds == (1701, 1702)
    assert aggregate.headline().mean == pytest.approx(0.6)
    assert aggregate.headline().spread == pytest.approx(0.4)
    assert aggregate.metrics["terminal.normalized_mse"].mean == pytest.approx(0.4)
    assert aggregate.metrics["terminal.baseline_relative_score"].count == 2
    assert aggregate.metrics["checkpoint.budget@0.25.rfs"].mean == pytest.approx(0.3)
    assert aggregate.metrics["checkpoint.terminal@1.rfs"].mean == pytest.approx(0.6)
    assert aggregate.metrics["credits.spent"].mean == pytest.approx(1200.0)
    assert aggregate.counts["status"] == {"completed": 2}
    assert aggregate.counts["submission_status"] == {"agent_submitted": 2}
    assert aggregate.counts["ledger_verified"] == {"true": 2}


def test_aggregate_rejects_incomparable_or_mislabeled_scorecards() -> None:
    first = _scorecard(1701, terminal_rfs=0.4, spent=1000.0)
    other_config = _scorecard(1702, terminal_rfs=0.4, spent=1000.0)
    other_config.config_digest = "different"
    with pytest.raises(ValueError, match="not comparable"):
        aggregate_scorecards({1701: first, 1702: other_config})

    other_condition = _scorecard(1702, terminal_rfs=0.4, spent=1000.0)
    first.condition = other_condition.condition = "neutral-v16"
    first.condition_digest = "first"
    other_condition.condition_digest = "second"
    with pytest.raises(ValueError, match="not comparable"):
        aggregate_scorecards({1701: first, 1702: other_condition})

    mislabeled = _scorecard(1702, terminal_rfs=0.4, spent=1000.0)
    mislabeled.condition = first.condition
    mislabeled.condition_digest = first.condition_digest
    with pytest.raises(ValueError, match="universe seeds"):
        aggregate_scorecards({1701: first, 1703: mislabeled})

    with pytest.raises(ValueError):
        aggregate_scorecards({})


def test_aggregate_uses_last_checkpoint_when_no_terminal_label_exists() -> None:
    card = _scorecard(1701, terminal_rfs=0.4, spent=1000.0)
    card.checkpoints[-1].label = "budget"

    aggregate = aggregate_scorecards({1701: card})

    assert aggregate.metrics["terminal.rfs"].mean == pytest.approx(0.4)


def test_aggregate_ladder_rungs_groups_by_policy_name() -> None:
    class _Rung:
        def __init__(self, name: str, rfs: float) -> None:
            self.name = name
            self.rfs = rfs
            self.normalized_mse = 1.0 - rfs
            self.l0_nmse = 0.1
            self.l1_nmse = 0.2
            self.experiments = 4
            self.instruments = 2
            self.credits_spent = "660"
            self.l1_passed = rfs > 0.5

    class _Result:
        def __init__(self, rungs) -> None:
            self.rungs = rungs

    aggregates = aggregate_ladder_rungs(
        {
            1701: _Result([_Rung("oracle", 0.9), _Rung("naive-fit-raw", 0.3)]),
            1702: _Result([_Rung("oracle", 1.0), _Rung("naive-fit-raw", 0.5)]),
        }
    )

    assert sorted(aggregates) == ["naive-fit-raw", "oracle"]
    assert aggregates["oracle"].metrics["rfs"].mean == pytest.approx(0.95)
    assert aggregates["oracle"].metrics["credits_spent"].mean == pytest.approx(660.0)
    assert aggregates["naive-fit-raw"].counts["l1_passed"] == {"false": 2}
    assert aggregates["oracle"].counts["l1_passed"] == {"true": 2}
