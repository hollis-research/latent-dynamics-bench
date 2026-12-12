from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import json

import pytest

from organon.cli import main
from organon.config import CampaignConfig, OrganonConfig, PriceConfig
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


def _tiny_config(tmp_path) -> OrganonConfig:
    return OrganonConfig(
        prices=PriceConfig(
            token_per_1k=Decimal("1"),
            experiment_run=Decimal("20"),
            instrument_build=Decimal("50"),
        ),
        campaign=CampaignConfig(
            initial_credits=Decimal("90"),
            universe_seed=911,
            experiment_steps=8,
            max_turns=4,
        ),
    )


def test_baseline_cli_runs_every_seed_and_writes_one_aggregate(
    monkeypatch, tmp_path, capsys
) -> None:
    config = _tiny_config(tmp_path)
    monkeypatch.setattr("organon.cli._config", lambda args: config)
    output = tmp_path / "run"

    assert main(["baseline", "--seeds", "2", "--seed", "911", "--output", str(output)]) == 0

    for seed in (911, 912):
        assert (output / f"seed-{seed}" / "baseline" / "scorecard.json").exists()
    report = json.loads((output / "seed-aggregate.json").read_text())
    assert report["schema_version"] == "organon.seed-aggregate.v1"
    assert report["command"] == "baseline"
    assert report["seeds"] == [911, 912]
    assert report["failed_seeds"] == 0
    terminal = report["entrants"]["baseline"]["metrics"]["terminal.rfs"]
    assert terminal["count"] == 2
    assert sorted(terminal["by_seed"]) == ["911", "912"]
    assert terminal["max"] - terminal["min"] == pytest.approx(terminal["spread"])
    assert report["entrants"]["baseline"]["counts"]["status"] == {"completed": 2}
    assert "Seed aggregate:" in capsys.readouterr().out


def test_single_seed_baseline_keeps_its_original_layout(monkeypatch, tmp_path) -> None:
    config = _tiny_config(tmp_path)
    monkeypatch.setattr("organon.cli._config", lambda args: config)
    output = tmp_path / "run"

    assert main(["baseline", "--seed", "911", "--output", str(output)]) == 0

    assert (output / "baseline" / "scorecard.json").exists()
    assert not (output / "seed-aggregate.json").exists()


def test_smoke_cli_aggregates_model_and_baseline_across_seeds(
    monkeypatch, tmp_path, capsys
) -> None:
    from types import SimpleNamespace

    from organon.labos import LMStudioModel

    models = (LMStudioModel("chat-a", "Chat A", "chat", True, max_context_length=8192),)

    class FakeClient:
        def discover_models(self, *, refresh: bool = False):
            return models

        def first_chat_model(self, candidates):
            return candidates[0]

    roots: list[Path] = []

    def fake_run_smoke(output_root, *, universe_seed, **kwargs):
        roots.append(Path(output_root))
        model_card = _scorecard(universe_seed, terminal_rfs=0.5, spent=1000.0)
        baseline_card = _scorecard(universe_seed, terminal_rfs=0.0, spent=2000.0)
        baseline_card.entrant_kind = "scripted_baseline"
        baseline_card.model = None
        return SimpleNamespace(
            model_result=SimpleNamespace(
                scorecard=model_card,
                artifacts=SimpleNamespace(scorecard=Path(output_root) / "scorecard.json"),
            ),
            baseline_result=SimpleNamespace(
                scorecard=baseline_card,
                artifacts=SimpleNamespace(
                    scorecard=Path(output_root) / "baseline.json"
                ),
            ),
        )

    monkeypatch.setattr("organon.cli._resolve_client", lambda *a, **k: FakeClient())
    monkeypatch.setattr("organon.campaign.run_smoke", fake_run_smoke)
    output = tmp_path / "run"

    assert main(["smoke", "--seeds", "3", "--seed", "1701", "--output", str(output)]) == 0

    assert [root.name for root in roots] == ["seed-1701", "seed-1702", "seed-1703"]
    report = json.loads((output / "seed-aggregate.json").read_text())
    assert report["command"] == "smoke"
    assert report["model"] == "chat-a"
    assert report["mode"] == "benchmark"
    assert report["seeds"] == [1701, 1702, 1703]
    assert sorted(report["entrants"]) == ["baseline", "model"]
    assert report["entrants"]["model"]["label"] == "chat-a"
    assert report["entrants"]["model"]["metrics"]["terminal.rfs"]["mean"] == pytest.approx(0.5)
    assert report["entrants"]["model"]["metrics"]["terminal.rfs"]["stdev"] == pytest.approx(0.0)
    assert report["entrants"]["baseline"]["metrics"]["terminal.rfs"]["count"] == 3
    assert "terminal.rfs: 0.500000" in capsys.readouterr().out


def test_failed_seed_is_reported_without_losing_the_completed_ones(
    monkeypatch, tmp_path, capsys
) -> None:
    config = _tiny_config(tmp_path)
    monkeypatch.setattr("organon.cli._config", lambda args: config)
    real = __import__(
        "organon.baselines", fromlist=["run_random_experimenter_baseline"]
    ).run_random_experimenter_baseline

    def flaky(output_root, **kwargs):
        if kwargs["universe_seed"] == 912:
            raise RuntimeError("simulator unavailable")
        return real(output_root, **kwargs)

    monkeypatch.setattr("organon.cli.run_random_experimenter_baseline", flaky)
    output = tmp_path / "run"

    assert main(["baseline", "--seeds", "2", "--seed", "911", "--output", str(output)]) == 2

    captured = capsys.readouterr()
    assert "seed 912 failed: RuntimeError: simulator unavailable" in captured.err
    report = json.loads((output / "seed-aggregate.json").read_text())
    assert report["failed_seeds"] == 1
    assert report["entrants"]["baseline"]["metrics"]["terminal.rfs"]["count"] == 1
