from __future__ import annotations

from pathlib import Path

from organon.baselines import fit_public_dynamical_predictor
from organon.baselines.calibration_ladder import ORACLE_RFS_FLOOR
from organon.labos import (
    Board,
    CampaignSandbox,
    CheckpointEndpoint,
    CreditMeter,
    DirectorSpawner,
    ProvenanceLedger,
)
from organon.score import measure_grammar_reachability, evaluate_restricted_predictor
from organon.score.experimental_taste import fit_purchased_design
from organon.sim import SimulationUniverse, SimulatorProcess, make_probe_suite
from organon.tool_router import CampaignToolRouter, ResearchPolicy


ROOT = Path(__file__).resolve().parents[1]


def test_public_oracle_scientist_passes_l1_end_to_end(tmp_path: Path) -> None:
    seed = 1701
    scoring_universe = SimulationUniverse(seed)
    suite = make_probe_suite(scoring_universe, seed=seed, cases=32)
    ceiling = measure_grammar_reachability(scoring_universe, suite)
    checkpoint = CheckpointEndpoint(
        lambda predictor: evaluate_restricted_predictor(predictor, suite),
        report_fractions=(1.0,),
    )
    workspace = tmp_path / "workspace"
    with SimulatorProcess(seed, cwd=ROOT) as simulator:
        router = CampaignToolRouter(
            simulator=simulator,
            sandbox=CampaignSandbox(workspace),
            board=Board(workspace / "board"),
            ledger=ProvenanceLedger(workspace / "ledger.jsonl", b"oracle-test"),
            credits=CreditMeter(2000),
            checkpoint=checkpoint,
            spawner=DirectorSpawner(
                director_id="director",
                model="scripted-oracle",
                director_budget=2000,
            ),
            research_policy=ResearchPolicy(
                deduplicate_reads=False,
                enforce_deadlines=False,
            ),
        )
        result = fit_public_dynamical_predictor(router)
        scored = router.submit_scheduled_checkpoint(
            budget_fraction=1.0,
            label="oracle-reachability",
        )

    # Four wideband port taps are the whole instrument budget: the hidden band
    # is unreachable without them and fully reachable with them.
    assert len(result.instrument_ids) == 4
    # An offline acquisition-independent fit must reproduce every coefficient.
    # The callback runs only after fitting and cannot supply missing observations.
    def compare_frozen(predictor: dict) -> dict:
        assert predictor == result.predictor
        return {"skill_raw": 0.5}

    receipts = ProvenanceLedger(workspace / "ledger.jsonl", b"oracle-test").records()
    offline = fit_purchased_design(receipts, workspace, compare_frozen)
    assert offline["skill_raw"] == 0.5
    assert offline["eligible_ids"] == list(result.experiment_ids)
    assert result.predictor["latent"]["mode_count"] == scoring_universe._latent_size
    # Two impulse trials per actuator were added to the sweep: an impulse
    # excites both layers through one actuator at once, which is what pins each
    # actuator map down on the path that carries an initial condition rather
    # than a steady forcing.  The whole set still costs under half the budget.
    assert 32 <= len(result.experiment_ids) <= 42
    assert scored.metrics["l1_nmse"] <= ceiling.l1_threshold_nmse
    # The ladder's acceptance floor, not machine precision.  Seed 1701 is the
    # hardest of the calibration seeds and the scripted policy lands at 0.96
    # there; the grammar itself still reaches ~1e-25 on the trusted payload, so
    # this gap is identification quality on noisy sensors rather than a limit
    # of what a submission can express.
    assert scored.metrics["score"] >= ORACLE_RFS_FLOOR
