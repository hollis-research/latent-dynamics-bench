from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal
import json

from organon.baselines import run_random_experimenter_baseline
from organon.config import CampaignConfig, OrganonConfig, PriceConfig
from organon.score.scorecard import comparable_scorecard_keys


def _small_config(*, budget: str) -> OrganonConfig:
    return OrganonConfig(
        prices=PriceConfig(
            token_per_1k=Decimal("1"),
            experiment_run=Decimal("20"),
            instrument_build=Decimal("50"),
        ),
        campaign=CampaignConfig(
            initial_credits=Decimal(budget),
            max_subagents=3,
            universe_seed=911,
            experiment_steps=8,
            checkpoint_fractions=(0.25, 0.50, 1.0),
            scheduled_wipe_fraction=0.50,
            max_turns=4,
            campaign_drive_limit=1.0,
        ),
    )


def _ledger_records(path) -> list[dict[str, object]]:
    return [json.loads(line)["record"] for line in path.read_text().splitlines()]


def test_random_experimenter_runs_full_pipeline_deterministically(tmp_path) -> None:
    config = _small_config(budget="90")
    first = run_random_experimenter_baseline(
        tmp_path / "first",
        campaign_id="baseline-a",
        config=config,
    )
    second = run_random_experimenter_baseline(
        tmp_path / "second",
        campaign_id="baseline-b",
        config=config,
    )

    assert first.scorecard.status == "completed"
    assert first.scorecard.entrant_kind == "scripted_baseline"
    assert first.scorecard.model is None
    assert set(first.scorecard.to_dict()) == comparable_scorecard_keys()
    assert first.ledger_verification.valid is True
    assert first.ledger_verification.records == first.experiment_count == 2
    assert first.instrument_count == 1
    assert first.scorecard.ledger_verified is True
    assert first.scorecard.telemetry["simulator_boundary"] == (
        "separate_process_json_rpc"
    )

    credits = first.scorecard.credits
    assert credits["spent"] == "90"
    assert credits["remaining"] == "0"
    assert credits["by_category"] == {"experiments": "40", "instruments": "50"}
    assert [checkpoint.budget_fraction for checkpoint in first.scorecard.checkpoints] == [
        0.25,
        0.5,
        1.0,
    ]
    assert len({checkpoint.rfs for checkpoint in first.scorecard.checkpoints}) == 1

    assert first.artifacts.scorecard.is_file()
    assert first.artifacts.ledger.is_file()
    assert len(list(first.artifacts.board.glob("*.md"))) == 1
    assert (first.artifacts.transcripts / "scripted-random.jsonl").is_file()
    assert (first.artifacts.workspace / "baseline-summary.json").is_file()
    assert len(list(first.artifacts.raw.glob("exp-*.csv"))) >= 2
    assert json.loads(first.artifacts.scorecard.read_text())["ledger_verified"] is True

    first_records = _ledger_records(first.artifacts.ledger)
    second_records = _ledger_records(second.artifacts.ledger)
    assert first_records == second_records
    assert [asdict(item) for item in first.scorecard.checkpoints] == [
        asdict(item) for item in second.scorecard.checkpoints
    ]
    assert first.scorecard.telemetry["checkpoint_metrics"] == (
        second.scorecard.telemetry["checkpoint_metrics"]
    )


def test_indivisible_budget_reports_exact_residue_and_terminal_checkpoint(
    tmp_path,
) -> None:
    result = run_random_experimenter_baseline(
        tmp_path,
        campaign_id="baseline-residue",
        config=_small_config(budget="95"),
    )

    assert result.scorecard.credits["spent"] == "90"
    assert result.scorecard.credits["remaining"] == "5"
    assert result.scorecard.telemetry["unspent_credits_exact"] == "5"
    assert result.scorecard.checkpoints[-1].budget_fraction == 1.0
    assert result.scorecard.checkpoints[-1].credits_spent == 90.0
    assert result.scorecard.ledger_verified is True
